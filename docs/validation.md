# Inference checks

## What fits in memory

Both entry points used the same H1 checkpoint on an NVIDIA GeForce RTX 5090 with PyTorch 2.8.0+cu128 and Diffusers 0.42.1. Each row ran in a fresh process. We limited the PyTorch CUDA allocator before loading the model and measured its peak allocated and reserved memory.

| Script | Allocator limit (MiB) | Batch | Cached transformer blocks | Peak allocated (MiB) | Peak reserved (MiB) | Time for 9 files (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Low VRAM | 2,048 | 1 | 0 / 25 | 1,182 | 2,000 | 11.50 |
| Fast | 6,000 | 2 | 7 / 25 | 5,033 | 5,568 | 6.90 |
| Fast | 18,000 | 2 | 25 / 25 | 9,729 | 11,404 | 4.24 |

These are **allocator limits on a 5090**. Physical 4 GB and 8 GB cards were not tested. CUDA context, driver memory, display workloads, and other applications consume additional VRAM. The fast path chooses which weights to keep on the GPU using available memory at startup. System RAM, disk throughput and PCIe bandwidth affect the streaming path.

The timer includes reading PNGs, the first forward pass and writing the results. It excludes Python startup, model loading and initial weight placement. This is a single run per configuration on eight distinct 512 × 512 sprites and one duplicate in a subfolder. All runs wrote nine sets of outputs and skipped them on a second invocation with `--skip-existing`.

## Numerical checks

- The exported file contains 580 tensors. They all matched their source tensors exactly. The checkpoint uses BF16 transformer weights and FP32 encoder, decoder and statistics tensors.
- With one input at a time, the streamed and fully resident BF16 paths produced identical normal, height, ratio, span and elevation tensors on two sprites.
- The two fast runs produced identical saved arrays for all nine inputs. Compared with the low-memory run, the largest per-image mean absolute difference in elevation was 0.290 source pixels over pixels with alpha ≥ 128. Batch size can affect floating-point results. These differences compare implementations and do not measure reconstruction accuracy.
- On CUDA devices without native BF16, the loader promotes the active transformer layer to FP32. Forcing this branch on the same 5090 produced finite outputs on two sprites. Peak PyTorch allocation was 1,980 MiB with batch size 1. The macOS CPU path also promotes one transformer layer at a time to FP32 to avoid slow BF16 matrix multiplication. Results can differ from BF16.

## Repeat a check

On a CUDA machine, put the weights in the repository root. Substitute your own 512 × 512 RGBA PNG folder for `sprites/`. Run each command in a fresh process.

```bash
python infer_low_vram.py sprites/ --output outputs/low --batch-size 1
python infer_fast.py sprites/ --output outputs/fast --batch-size 1
```

To reproduce an allocator limit, use a short wrapper before invoking either entry point. The following example sets a 2,048 MiB limit.

```python
import runpy
import sys
import torch

limit = 2048 * 1024**2
total = torch.cuda.get_device_properties(0).total_memory
torch.cuda.set_per_process_memory_fraction(limit / total)
sys.argv = ["infer_low_vram.py", "sprites/", "--output", "outputs/limited"]
runpy.run_path(sys.argv[0], run_name="__main__")
```
