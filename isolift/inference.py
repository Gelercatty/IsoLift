"""Batch inference for RGBA sprites."""

import argparse
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image

from .model import IsoLift

OUTPUTS = ("normal.png", "height.png", "geometry.npz")


def read_sprite(path):
    with Image.open(path) as image:
        if "A" not in image.getbands() and "transparency" not in image.info:
            raise ValueError("Expected an RGBA sprite with an alpha channel")
        if image.size != (512, 512):
            raise ValueError("Expected a 512 x 512 sprite. Fit it onto a transparent square canvas first.")
        rgba = np.array(image.convert("RGBA"))
    if not (rgba[..., 3] >= 128).any():
        raise ValueError("No foreground pixels with alpha >= 128")
    return torch.from_numpy(rgba).permute(2, 0, 1)


def save_maps(directory, maps, alpha):
    data = {key: value.float().cpu().numpy() for key, value in maps.items()}
    if not all(np.isfinite(x).all() for x in data.values()):
        raise ValueError("Non-finite predictions")
    directory.mkdir(parents=True, exist_ok=True)
    normal = data["normal"].transpose(1, 2, 0) * 0.5 + 0.5
    height = np.repeat(data["height"].transpose(1, 2, 0), 3, axis=-1)
    # Publish only complete files. The NPZ is the last file checked on resume.
    with TemporaryDirectory(dir=directory) as tmp:
        staging = Path(tmp)
        for name, rgb in (("normal", normal), ("height", height)):
            pixels = np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
            Image.fromarray(np.dstack((pixels, alpha))).save(staging / f"{name}.png")
        np.savez(staging / "geometry.npz", alpha=alpha, **data)
        for name in OUTPUTS:
            (staging / name).replace(directory / name)


def discover(source, output):
    source, output = source.resolve(), output.resolve()
    if source.is_file():
        return [(source, output / source.stem)]
    if not source.is_dir() or source.is_relative_to(output):
        raise ValueError("Pass a PNG or an input folder separate from the output folder")
    return [(p, output / p.relative_to(source).with_suffix(""))
            for p in sorted(source.rglob("*"))
            if p.suffix.lower() == ".png" and p.is_file() and not p.is_relative_to(output)]


def cache_weights(model, batch_size):
    """Keep as much of the model resident as fits after allowing for activations."""
    mib = 1024**2
    free, total = torch.cuda.mem_get_info()
    cap = torch.cuda.get_per_process_memory_fraction() * total
    free = min(free, cap - torch.cuda.memory_reserved())
    dtype = model.dit.x_embedder.weight.dtype
    reserve = (2304 + 640 * (batch_size - 1)) * mib
    if dtype == torch.float32:
        reserve *= 1.55
    budget = free - reserve
    dit = model.dit
    blocks = [*dit.transformer_blocks, *dit.single_transformer_blocks]
    layers = [*blocks, dit.double_stream_modulation_img, *dit.extra_stream_modulations,
              dit.single_stream_modulation]
    for layer in layers + [model.encoder, model.quant_conv, *model.decoders.values()]:
        target = dtype if layer in layers else torch.float32
        cost = sum(x.numel() * target.itemsize for x in layer.state_dict().values())
        if cost <= budget:
            layer.to(device="cuda", dtype=target)
            budget -= cost
    count = sum(next(b.parameters()).is_cuda for b in blocks)
    print(f"Cached {count}/{len(blocks)} transformer blocks on CUDA")


def batches(jobs, size, failed):
    batch = []
    for path, dest in jobs:
        try:
            image = read_sprite(path)
        except (OSError, ValueError) as exc:
            failed.append(path)
            print(f"{path}: {exc}", file=sys.stderr)
            continue
        batch.append((path, dest, image))
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def predict_batch(model, batch):
    rgba = torch.stack([item[2] for item in batch])
    try:
        maps = {key: value.cpu() for key, value in model(rgba).items()}
    except torch.cuda.OutOfMemoryError:
        if len(batch) == 1:
            raise
    else:
        yield batch, maps
        return
    # Leave the exception handler before retrying, so the traceback releases tensors.
    torch.cuda.empty_cache()
    split = len(batch) // 2
    print(f"Out of VRAM for {len(batch)} sprites. Retrying in smaller batches.", file=sys.stderr)
    yield from predict_batch(model, batch[:split])
    yield from predict_batch(model, batch[split:])


def process(model, jobs, batch_size):
    failed = []
    start = time.perf_counter()
    groups = batches(jobs, batch_size, failed)
    for batch, maps in (pair for group in groups for pair in predict_batch(model, group)):
        for i, (path, dest, image) in enumerate(batch):
            try:
                save_maps(dest, {k: v[i] for k, v in maps.items()}, image[3].numpy())
            except (OSError, ValueError) as exc:
                failed.append(path)
                print(f"{path}: {exc}", file=sys.stderr)
                continue
            print(f"{path.name} -> {dest}  span={maps['span_px'][i]:.3f} px", flush=True)
    print(f"{len(jobs)-len(failed)} succeeded, {len(failed)} failed in {time.perf_counter()-start:.2f}s")
    return failed


def main(*, fast):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="512 x 512 RGBA PNG or directory (recursive)")
    parser.add_argument("--weights", type=Path, default=Path("isolift.safetensors"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--batch-size", type=int, default=2 if fast else 1,
                        help="Sprites per forward pass (default %(default)s)")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip sprites with all three output files")
    if not fast:
        parser.add_argument("--device", choices=("cuda", "cpu"),
                            default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    try:
        jobs = discover(args.input, args.output)
    except ValueError as exc:
        parser.error(str(exc))
    if not jobs:
        parser.error("No PNG files found")
    if len({d for _, d in jobs}) != len(jobs):
        parser.error("Two input filenames map to the same output folder")
    if args.skip_existing:
        jobs = [(p, d) for p, d in jobs if not all((d / name).is_file() for name in OUTPUTS)]
        if not jobs:
            print("All results already exist")
            return
    if not args.weights.is_file():
        parser.error(f"Missing {args.weights}. Pass --weights with the local IsoLift checkpoint.")
    device = "cuda" if fast else args.device
    size = min(len(jobs), args.batch_size)
    if device == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA unavailable. Try infer_low_vram.py with --device cpu.")
        torch.cuda.reset_peak_memory_stats()
    try:
        model = IsoLift.from_pretrained(args.weights, device=device)
        if fast:
            cache_weights(model, size)
        failed = process(model, jobs, size)
    except torch.cuda.OutOfMemoryError:
        parser.error("Out of VRAM. Use infer_low_vram.py with --batch-size 1 or --device cpu.")
    if device == "cuda":
        print(f"PyTorch peak allocated {torch.cuda.max_memory_allocated()/2**20:.0f} MiB, "
              f"reserved {torch.cuda.max_memory_reserved()/2**20:.0f} MiB")
    if failed:
        raise SystemExit(1)
