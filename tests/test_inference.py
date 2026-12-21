import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKLFlux2
from PIL import Image
from safetensors.torch import save_file

from isolift.inference import discover, predict_batch, process
from isolift.model import GeometryTransformer, IsoLift, alpha_long_side


def toy_model():
    def vae(channels):
        return AutoencoderKLFlux2(in_channels=channels, out_channels=channels,
                                  block_out_channels=(8, 8, 8, 8), layers_per_block=1,
                                  norm_num_groups=4)
    torch.manual_seed(17)
    return IsoLift(GeometryTransformer(heads=1, head_dim=32, dual_layers=1, single_layers=1),
                   vae(3), vae(3), vae(1)).eval()


class GeometryTest(unittest.TestCase):
    def test_architecture(self):
        model = IsoLift.empty().eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 4_010_941_509)
        outputs = model(torch.empty(1, 4, 512, 512, dtype=torch.uint8, device="meta"))
        self.assertEqual({k: tuple(t.shape) for k, t in outputs.items()}, {
            "normal": (1, 3, 512, 512), "height": (1, 1, 512, 512),
            "elevation_px": (1, 1, 512, 512), "scale_ratio": (1,), "span_px": (1,)
        })

    def test_inclusive_alpha(self):
        alpha = torch.full((3, 8, 10), 127, dtype=torch.uint8)
        alpha[1, 7, 9] = 128
        alpha[2, 1:5, 3:10] = 255
        self.assertEqual(alpha_long_side(alpha).tolist(), [0, 1, 7])

    def test_small_network(self):
        model = toy_model()
        rgba = torch.randint(0, 256, (2, 4, 32, 48), dtype=torch.uint8)
        rgba[0, 3].zero_()
        rgba[1, 3].fill_(255)
        result = model(rgba)
        other = model(rgba.float() / 255)
        for key, value in result.items():
            torch.testing.assert_close(value, other[key])
        torch.testing.assert_close(result["normal"].norm(dim=1), torch.ones(2, 32, 48))
        torch.testing.assert_close(result["span_px"], result["scale_ratio"] * torch.tensor([0, 48]))
        torch.testing.assert_close(result["elevation_px"],
                                   result["height"] * result["span_px"][:, None, None, None])
        with self.assertRaises(ValueError):
            model(rgba[:, :, :, :-1])

    def test_wrong_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "wrong.safetensors"
            save_file({"tensor": torch.zeros(1)}, str(path))
            with self.assertRaisesRegex(ValueError, "IsoLift-H1"):
                IsoLift.from_pretrained(path)


class FolderTest(unittest.TestCase):
    def test_retry(self):
        def limited(x):
            if len(x) > 1:
                raise torch.cuda.OutOfMemoryError("simulated")
            return {"result": x + 1}

        batch = [(None, None, torch.tensor(i)) for i in range(3)]
        with redirect_stderr(io.StringIO()) as err:
            result = [maps["result"].item() for _, maps in predict_batch(limited, batch)]
        self.assertIn("Retrying", err.getvalue())
        self.assertEqual(result, [1, 2, 3])

    def test_nested_batch(self):
        sizes = []

        def predict(x):
            sizes.append(len(x))
            field = torch.ones_like(x[:, :1], dtype=torch.float32)
            return {"height": field * 1.25, "normal": field.repeat(1, 3, 1, 1),
                    "elevation_px": field * 640, "scale_ratio": torch.ones(len(x)),
                    "span_px": torch.full((len(x),), 512.)}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            out = root / "results"
            for name in ("a/tree.png", "b/tree.png", "house.PNG"):
                p = root / name
                p.parent.mkdir(exist_ok=True)
                Image.new("RGBA", (512, 512), (0, 0, 0, 255)).save(p)
            bad = root / "bad.png"
            bad.write_bytes(b"broken")
            jobs = discover(root, out)
            with redirect_stdout(io.StringIO()) as log, redirect_stderr(io.StringIO()) as err:
                self.assertEqual(process(predict, jobs, 2), [bad])
            self.assertIn("bad.png", err.getvalue())
            self.assertIn("3 succeeded, 1 failed", log.getvalue())
            self.assertEqual(sizes, [2, 1])
            self.assertEqual(discover(root, out), jobs)
            for name in ("a/tree", "b/tree", "house"):
                with np.load(out / name / "geometry.npz") as data:
                    self.assertEqual(data["height"][0, 0, 0], 1.25)
                    self.assertEqual(data["alpha"][0, 0], 255)
                for filename in ("height.png", "normal.png"):
                    with Image.open(out / name / filename) as image:
                        self.assertEqual(image.mode, "RGBA")
