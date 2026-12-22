<p align="center">
  <a href="https://gelercatty.github.io/IsoLift/?lang=en"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/teaser.png">
    <img src="docs/teaser.webp" width="100%" alt="IsoLift — 2D sprite sorting on the left and predicted height and normals on the right. Play Lamplighter.">
  </picture></a>
</p>

<p align="center">
  <strong>Lifting Hand-Drawn Isometric Sprites into Relightable Game Assets</strong><br>
  <sub>Left · 2D sprite sorting &nbsp; / &nbsp; Right · IsoLift height and normals</sub>
</p>

<p align="center">
  <a href="https://gelercatty.github.io/IsoLift/?lang=en"><strong>▶&nbsp;Play&nbsp;demo</strong></a> ·
  <a href="https://huggingface.co/GelerCAT/IsoLift"><strong>Weights</strong></a> ·
  <a href="#quick-start"><strong>Quick&nbsp;start</strong></a> ·
  <a href="README.zh-CN.md">中文</a>
</p>

**IsoLift** predicts surface normals and height from a single isometric sprite. Run it once, then move a lantern or switch from noon to night in your renderer without redrawing the sprite.

| Sprite | Normals | Height |
| :---: | :---: | :---: |
| <img src="examples/windmill.png" width="336" alt="Hand-drawn windmill"> | <img src="docs/normal.png" width="336" alt="Predicted normals on the blades, roof and walls"> | <img src="docs/height.png" width="336" alt="Height map with brighter pixels higher above the base"> |

## Camera model

The **H1 weights** were trained with a fixed **orthographic camera** at **45° azimuth** and **30° elevation**. The camera looks diagonally across the ground plane, 30° down from horizontal, with vertical edges upright.

**Check the artwork.** A square ground tile aligned with the world axes projects to a **2:1 diamond** (for example, 128 px wide and 64 px tall). Keep the sprite on a **512 × 512 RGBA** canvas with transparent padding. The 2:1 ratio applies only to the tile.

The view is already drawn into the sprite. IsoLift takes no camera parameters and does not correct perspective. Perspective views, top-down views and other elevations, including the 35.26° of a true isometric projection, can produce unreliable normals and heights.

## Production pipeline

![A church sprite and cached geometry feed the same scene at noon and at night.](docs/production-pipeline.png)

The renderer combines cached sprite geometry with 3D objects in a shared depth test. It can reuse the resulting G-buffer under different lights. Moving an object requires a new render but no new model inference.

## Quick start

### 1. Install

Use **Python 3.11 or 3.12**. We recommend **16 GB of system RAM** or more. For GPU inference, use a CUDA build of PyTorch 2.8.0. These commands work on Linux and macOS.

```bash
git clone https://github.com/Gelercatty/IsoLift.git
cd IsoLift
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Download the weights

Save [**isolift.safetensors** · 8.29 GB](https://huggingface.co/GelerCAT/IsoLift/resolve/main/isolift.safetensors) in the repository root, beside the inference scripts. Both scripts use this single file and can run offline.

<details>
<summary>Download and verify from the terminal</summary>

```bash
curl -fL -C - -o isolift.safetensors \
  https://huggingface.co/GelerCAT/IsoLift/resolve/main/isolift.safetensors
shasum -a 256 -c SHA256SUMS
```

The checkpoint includes the RGB encoder, transformer, both decoders and latent statistics. The expected digest is in [SHA256SUMS](SHA256SUMS).

</details>

### 3. Run the windmill example

Choose **one** command. Each writes the two previews above and `geometry.npz` to `outputs/windmill/`.

**Fast · CUDA with 8 GB or more**

```bash
python infer_fast.py examples/windmill.png
```

**Low VRAM · CUDA with 4 GB**

```bash
python infer_low_vram.py examples/windmill.png
```

**CPU**

```bash
python infer_low_vram.py examples/windmill.png --device cpu
```

> [!NOTE]
> We tested the 4 GB and 8 GB targets by limiting PyTorch's allocator on an RTX 5090. Physical 4 GB and 8 GB cards remain untested. [See peak memory and numerical checks](docs/validation.md).

## Batch inference

Replace the example with a **512 × 512 RGBA PNG** or a folder of sprites. Use transparent padding. Both scripts load the model once, scan subfolders and process the final partial batch.

| Mode | Default batch | Memory use |
| --- | :---: | --- |
| Fast | 2 | Caches as many layers as free GPU memory allows |
| Low VRAM | 1 | Streams layers from system RAM |
| CPU | 1 | Runs the low-memory script without CUDA |

```bash
python infer_fast.py sprites/ --output results/ --batch-size 2 --skip-existing
```

```bash
python infer_low_vram.py sprites/ --output results/ --skip-existing
```

<details>
<summary>Custom weights, resuming a batch and invalid images</summary>

- **Weights** — Use `--weights models/isolift.safetensors` to load a checkpoint from another directory.
- **Batch size** — Keep `--batch-size 1` on 4 GB cards. If a batch exceeds available CUDA memory, the scripts retry in smaller groups. Use the same hardware and batch size when comparing floating-point results.
- **Resuming** — `--skip-existing` skips a sprite if all three outputs exist. It does not detect changes to inputs or weights. After a change, use a fresh output directory or omit the flag.
- **Invalid images** — Each sprite needs at least one pixel with alpha ≥ 128. The scripts report invalid files, continue with the rest and return a nonzero exit code if any failed.

</details>

## Use the predictions

The output mirrors the input folder. For example, running the batch above on `sprites/town/inn.png` produces three files.

```text
results/town/inn/
├── normal.png
├── height.png
└── geometry.npz
```

Both PNG previews preserve the original alpha and clamp values to the display range. For rendering, read the full predictions from **`geometry.npz`** and mask the background with `alpha`.

Camera-space normals use **+X right, +Y up and +Z toward the viewer**. A flat, upward-facing surface has a normal of approximately `(0, 0.866, 0.5)` in this view. Height measures vertical displacement along the world up axis from the lowest visible point.

<details>
<summary>Array shapes, units and a NumPy example</summary>

| Array | Shape | Meaning |
| --- | --- | --- |
| `normal` | 3 × H × W | Camera-space shading normal, XYZ |
| `height` | 1 × H × W | Height relative to the lowest visible point, typically 0 to 1 |
| `scale_ratio` | scalar | Height span divided by the longer side of the foreground box |
| `span_px` | scalar | Estimated vertical span in source pixels |
| `elevation_px` | 1 × H × W | `height × span_px` |
| `alpha` | H × W | Original uint8 alpha. All other arrays are float32. |

```python
import numpy as np

with np.load("outputs/windmill/geometry.npz") as maps:
    foreground = maps["alpha"] >= 128
    z = maps["elevation_px"][0]
    print("Mean foreground elevation in pixels", z[foreground].mean())
```

Multiply `elevation_px` by world units per source pixel and add the placement height of the instance. Transform the normals into your renderer's coordinate system before shading.

</details>

## Model architecture

![The RGB encoder and single-step transformer predict normals, relative height and scale for a windmill.](docs/model-architecture.png)

IsoLift predicts normals, relative height and a scale ratio in one pass. Multiply the ratio by the longer side of the foreground bounding box to get the height span in source pixels. The box includes both endpoints and uses alpha ≥ 128.

### Limitations

IsoLift was trained on synthetic sprites. A single view leaves hidden faces, absolute scale and painted light ambiguous. Check thin objects and partially transparent edges for artifacts.

<details>
<summary>Inspect the model and run tests without weights</summary>

```bash
python -m isolift.model
python -m unittest discover -s tests -v
```

The first command builds the 4,010,941,509-parameter network on the PyTorch meta device. The tests run a small randomly initialized model and check batch processing.

</details>

## License

The code and H1 weights are available under [Apache-2.0](LICENSE). IsoLift adapts [FLUX.2 Klein Base 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) by Black Forest Labs and uses [Diffusers](https://github.com/huggingface/diffusers). See [NOTICE](NOTICE) for attribution and changes.
