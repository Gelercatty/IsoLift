# IsoLift

[English](README.md) · [试玩《双岛点灯人》](https://gelercatty.github.io/IsoLift/) · [生产管线](#生产管线) · [模型架构](#模型架构) · [显存和数值验证](docs/validation.md)

[![IsoLift · 夜色中，四盏路灯照亮双岛上的小径。](docs/teaser.png)](https://gelercatty.github.io/IsoLift/)

IsoLift 从单张等距视角 RGBA 精灵图预测可见表面的相机空间法线和相对高度。渲染器可以保留原画的颜色、透明度和像素位置，在运行时调整光照。

## 生产管线

![教堂原画和缓存贴图经过共享深度测试，写入场景 G-buffer，在正午和夜晚两种光照下渲染。](docs/production-pipeline.png)

每张精灵图只需离线推理一次。运行时，渲染器复用原画和缓存的几何贴图，移动物体或改变光照都无需重新推理。

## 模型架构

![风车原画经过 RGB 编码器和单步 Transformer，得到法线、相对高度和尺度。](docs/model-architecture.png)

模型一次前向计算就能预测法线、相对高度和尺度。将尺度头预测的比例乘以前景包围盒长边，就能得到以原图像素为单位的高度跨度。

## 安装

建议使用 Python 3.11 或 3.12。GPU 推理需要支持 CUDA 的 PyTorch 2.8.0。以下命令适用于 macOS 和 Linux。

```bash
git clone https://github.com/Gelercatty/IsoLift.git
cd IsoLift
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

从 [Hugging Face](https://huggingface.co/GelerCAT/IsoLift) 下载 [`isolift.safetensors`](https://huggingface.co/GelerCAT/IsoLift/resolve/main/isolift.safetensors)，放在两个推理脚本旁边。用 [SHA256SUMS](SHA256SUMS) 核对文件。这个约 8.29 GB 的文件已经包含 RGB 编码器、Transformer、两套几何解码器和潜变量统计，之后可离线推理。

## 单张与跑批

准备 **512 × 512 RGBA PNG**，留白用透明像素。将下列命令里的 `sprites/` 换成图片目录或单个 PNG 路径。

```bash
# 8 GB 及以上的 CUDA 显卡。根据空闲显存缓存模型层，默认每批 2 张。
python infer_fast.py sprites/ --output results/ --batch-size 2

# 4 GB 显存目标。权重按层传到显卡，默认每批 1 张。
python infer_low_vram.py sprites/ --output results/ --batch-size 1

# 纯 CPU 单图推理，也可以传入整个目录。
python infer_low_vram.py sprites/town/inn.png --output preview/ --device cpu
```

两个脚本都递归读取子目录，模型只加载一次，最后不足一批的图片照常处理。可以用 `--weights /path/to/isolift.safetensors` 指定权重位置。建议准备至少 16 GB 系统内存。

- 用 `--skip-existing` 续跑。若三份文件都存在就跳过，不检查输入或模型是否变化。换权重或修改原图后，请换输出目录或去掉此选项。
- 多张同时推理遇到 CUDA 显存不足时会拆小批次重试。4 GB 显卡请保持每批 1 张。实测使用 RTX 5090 限制 PyTorch 可分配显存，尚未在物理 4 GB 和 8 GB 显卡上验证。驱动、桌面和其他程序也会占用显存。
- 文件损坏、尺寸不符、缺少 Alpha 或没有 Alpha ≥ 128 的前景时，会报告错误并继续处理其余文件。只要有失败项，最终退出码就非零。
- 推理批量可能影响浮点结果。对照两种模式时，请在相同硬件上固定相同的批量。

## 输出

以 `sprites/` 为输入目录时，`sprites/town/inn.png` 的结果保存在 `results/town/inn/`。两张预览图 `normal.png` 和 `height.png` 保留原始 Alpha。渲染请读 `geometry.npz`，其中浮点值保留超出预览范围的预测。

| 数组 | 形状 | 含义 |
| --- | --- | --- |
| `normal` | 3 × H × W | 相机空间 XYZ 着色法线。接入渲染器前要转换到所用坐标系 |
| `height` | 1 × H × W | 相对可见最低点的归一化高度，通常在 0 到 1 之间 |
| `scale_ratio` | 标量 | 预测高度跨度与前景包围盒长边之比 |
| `span_px` | 标量 | 比例乘以 Alpha ≥ 128 的包围盒长边，首尾像素都计入 |
| `elevation_px` | 1 × H × W | `height × span_px`，单位为原图像素 |
| `alpha` | H × W | 原图 uint8 透明度，其余数组均为 float32 |

请按原图透明度遮掉背景。场景中的世界高度等于放置高度加上 `elevation_px` 乘以每个原图像素的世界长度。模型训练使用俯角 30° 的正交合成视图，无法从单张图确定背面、绝对尺度或原画中已经画入的光照。细杆、半透明边缘和特殊视角需要人工检查。

## 无权重自检

```bash
python -m isolift.model
python -m unittest discover -s tests -v
```

第一条命令在 meta 设备上构造完整网络，参数总数应为 4,010,941,509。测试还会执行一个随机初始化的小网络，核验输出与目录跑批。

## 许可证

代码和独立发布的模型权重均使用 [Apache-2.0](LICENSE)。上游模型为 Black Forest Labs 的 [FLUX.2 Klein Base 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B)。上游声明和改动说明见 [NOTICE](NOTICE)。
