# IsoLift

**Lifting Hand-Drawn Isometric Sprites into Relightable Game Assets**

[中文说明](README.zh-CN.md) · [Play Lamplighter](https://gelercatty.github.io/IsoLift/?lang=en) · [Production pipeline](#production-pipeline) · [Model architecture](#model-architecture) · [Memory tests](docs/validation.md)

[![IsoLift — Four lanterns light the paths across two islands at night.](docs/teaser.png)](https://gelercatty.github.io/IsoLift/?lang=en)

IsoLift takes a transparent sprite and predicts a shading normal and a height for each visible pixel in a single forward pass. A renderer can reuse this geometry to change the lighting while keeping the original artwork aligned with the pixel grid.

## Production pipeline

![A church sprite and its cached maps feed a shared depth test and G-buffer for noon and night lighting.](docs/production-pipeline.png)

Run IsoLift once per sprite. At runtime, the renderer reuses the original artwork and cached geometry as you move objects or change the lighting.

## Model architecture

![A windmill sprite passes through the RGB encoder and one-step transformer to predict normals, height and scale.](docs/model-architecture.png)

The model predicts normals, relative height and scale in one pass. Multiplying the predicted scale ratio by the longer side of the foreground bounding box gives the height span in source pixels.

## Quick start

Use Python 3.11 or 3.12. Install a CUDA build of PyTorch 2.8.0 for GPU inference. The low-memory entry point can also run on CPU.

```bash
git clone https://github.com/Gelercatty/IsoLift.git
cd IsoLift
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download [**isolift.safetensors**](https://huggingface.co/GelerCAT/IsoLift/resolve/main/isolift.safetensors) from [Hugging Face](https://huggingface.co/GelerCAT/IsoLift) and place it beside the two scripts. Check the file against [SHA256SUMS](SHA256SUMS). The single 8.29 GB file includes the RGB encoder, transformer, both decoders and all latent statistics. Inference runs offline.

Use a 512 × 512 RGBA PNG with transparent padding. Replace `sprites/` with a file or folder and choose one command.

| Target | Command | Default sprites per forward pass |
| --- | --- | ---: |
| 8 GB or larger CUDA GPU | `python infer_fast.py sprites/ --output results/` | 2 |
| 4 GB CUDA GPU | `python infer_low_vram.py sprites/ --output results/` | 1 |
| CPU | `python infer_low_vram.py sprites/ --output results/ --device cpu` | 1 |

The fast script keeps as many layers on the GPU as the available memory allows. The low-memory script streams the large layers from system RAM. Both use the same checkpoint. The VRAM targets are based on [allocator-limited tests](docs/validation.md) on a larger GPU. Allow enough system RAM for the mapped weights and runtime. We recommend 16 GB or more.

## Batch inference

Both scripts search subfolders recursively, load the model once, and process the final partial batch. You can point to a checkpoint outside the repository and resume an interrupted run.

```bash
python infer_fast.py sprites/ --weights models/isolift.safetensors --batch-size 2 --output results/ --skip-existing
python infer_low_vram.py sprites/town/inn.png --weights models/isolift.safetensors --output preview/
```

- `--batch-size` controls simultaneous inference. Keep it at 1 for 4 GB cards. If a batch runs out of CUDA memory, the scripts retry it in smaller groups. For the closest comparison between runs, use the same batch size and hardware.
- `--skip-existing` skips a sprite when all three files exist. It does not check whether the input or model changed. Use a fresh output folder for new weights or edited inputs.
- Invalid images are reported and skipped. A run with any failed images exits with a nonzero status. The scripts reject inputs without alpha or without a foreground pixel at alpha ≥ 128.

## Read the predictions

For `sprites/town/inn.png` under input folder `sprites/`, the output folder is `results/town/inn/`. It contains `normal.png` and `height.png` for preview, plus `geometry.npz` for rendering. The PNGs retain the original alpha. Only the previews clamp values to the display range.

| Array | Shape | Meaning |
| --- | --- | --- |
| `normal` | 3 × H × W | Camera-space shading normal, XYZ |
| `height` | 1 × H × W | Relative height above the lowest visible point, typically 0 to 1 |
| `scale_ratio` | scalar | Predicted height span divided by the longer side of the foreground box |
| `span_px` | scalar | Estimated vertical span in source pixels |
| `elevation_px` | 1 × H × W | Relative height multiplied by the span |
| `alpha` | H × W | Original uint8 alpha. The other arrays are float32. |

```python
import numpy as np

with np.load("results/town/inn/geometry.npz") as maps:
    foreground = maps["alpha"] >= 128
    z = maps["elevation_px"][0]
    print("Mean foreground elevation in pixels", z[foreground].mean())
```

Use the source alpha to mask the geometry. The scale calculation counts both endpoints of the alpha ≥ 128 bounding box. A renderer can convert pixel elevation to world height by multiplying it by world units per source pixel and adding the instance's placement height. Transform normals into your renderer's basis before shading.

IsoLift was trained on synthetic orthographic views at 30° elevation. It predicts visible surfaces. Hidden faces, absolute scale, and lighting already painted into the sprite remain ambiguous. Thin objects and partially transparent edges may produce artifacts.

## Inspect the model without weights

```bash
python -m isolift.model
python -m unittest discover -s tests -v
```

The first command constructs the 4,010,941,509-parameter network on the PyTorch meta device. The tests also execute a small randomly initialized model and check batch processing.

## License

IsoLift code and the separate H1 weights are released under [Apache-2.0](LICENSE). The architecture adapts [FLUX.2 Klein Base 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) by Black Forest Labs and uses [Diffusers](https://github.com/huggingface/diffusers). See [NOTICE](NOTICE) for attribution and changes.
