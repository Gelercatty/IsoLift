<p align="center">
  <a href="https://gelercatty.github.io/IsoLift/"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/teaser.png">
    <img src="docs/teaser.webp" width="100%" alt="IsoLift · 左侧使用 2D 排序，右侧使用预测的高度和法线。点击试玩《双岛点灯人》。">
  </picture></a>
</p>

<p align="center">
  <strong>让手绘等距精灵随游戏中的光照变化</strong><br>
  <sub>左侧为 2D 排序 &nbsp; / &nbsp; 右侧使用 IsoLift 预测的高度和法线</sub>
</p>

<p align="center">
  <a href="https://gelercatty.github.io/IsoLift/"><strong>▶&nbsp;在线试玩</strong></a> ·
  <a href="https://huggingface.co/GelerCAT/IsoLift"><strong>模型权重</strong></a> ·
  <a href="#快速开始"><strong>快速开始</strong></a> ·
  <a href="README.md">English</a>
</p>

**IsoLift** 从一张等距精灵图预测表面法线和高度。每张图只需推理一次。之后在渲染器中移动路灯，或把正午切换到夜晚，光影都会随物体形状变化，无需重绘原图。

| 输入原图 | 表面法线 | 相对高度 |
| :---: | :---: | :---: |
| <img src="examples/windmill.png" width="336" alt="手绘风车精灵图"> | <img src="docs/normal.png" width="336" alt="叶片、屋顶和墙面的预测法线"> | <img src="docs/height.png" width="336" alt="预测高度图，越亮的位置越高"> |

## 适用的相机模型

**H1 权重**使用固定的**正交相机**训练，**方位角 45°，俯角 30°**。相机沿地面网格的对角线方向，从水平线向下看 30°，画面中的竖直边保持竖直。

**可用地砖检查视角。** 沿世界坐标轴摆放的水平正方形地砖，投影后应为**宽高比 2:1 的菱形**，例如宽 128 像素、高 64 像素。这个比例只描述地砖。输入仍用 **512 × 512 RGBA** 画布，空白处填透明像素。

视角由精灵原画决定。推理时无需传入相机参数，模型也不会自动校正透视。透视图、正俯视图或其他俯角的素材（包括严格等轴测投影的 35.26° 俯角）都可能出现法线和高度偏差。

## 生产管线

![教堂精灵图和缓存的几何贴图用于渲染同一场景的正午与夜景。](docs/production-pipeline.png)

渲染器让精灵图的缓存几何与三维物体一起参与深度测试。切换光照时可以复用同一份 G-buffer。移动物体后只需重新渲染，无需再次运行模型。

## 快速开始

### 1. 安装依赖

使用 **Python 3.11 或 3.12**，建议配备 **16 GB 以上系统内存**。使用显卡推理时，请安装支持 CUDA 的 PyTorch 2.8.0。以下命令适用于 Linux 和 macOS。

```bash
git clone https://github.com/Gelercatty/IsoLift.git
cd IsoLift
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. 下载权重

从 Hugging Face 下载 [**isolift.safetensors** · 8.29 GB](https://huggingface.co/GelerCAT/IsoLift/resolve/main/isolift.safetensors)，放在仓库根目录，与两个推理脚本同级。两个脚本共用这一份权重，下载后可离线推理。

<details>
<summary>在终端下载并校验文件</summary>

```bash
curl -fL -C - -o isolift.safetensors \
  https://huggingface.co/GelerCAT/IsoLift/resolve/main/isolift.safetensors
shasum -a 256 -c SHA256SUMS
```

权重文件包含 RGB 编码器、Transformer、两套解码器和潜变量统计。校验值见 [SHA256SUMS](SHA256SUMS)。

</details>

### 3. 运行风车示例

按设备选择一条命令。运行后，在 `outputs/windmill/` 查看上面的两张预览图和渲染所需的 `geometry.npz`。

**速度优先 · 面向 8 GB 及以上显存的 CUDA 显卡**

```bash
python infer_fast.py examples/windmill.png
```

**低显存 · 面向 4 GB 显存的 CUDA 显卡**

```bash
python infer_low_vram.py examples/windmill.png
```

**纯 CPU**

```bash
python infer_low_vram.py examples/windmill.png --device cpu
```

> [!NOTE]
> 4 GB 和 8 GB 是目标显存配置。实测使用 RTX 5090 限制 PyTorch 可分配显存，尚未在物理 4 GB 和 8 GB 显卡上验证。[查看显存峰值和数值验证](docs/validation.md)

## 批量推理

将示例路径换成自己的 **512 × 512 RGBA PNG** 或图片目录，留白处使用透明像素。两个脚本都会递归读取子目录，模型只加载一次，最后不足一批的图片也会处理。

| 模式 | 默认每批张数 | 内存使用方式 |
| --- | :---: | --- |
| 速度优先 | 2 | 根据空闲显存缓存模型层 |
| 低显存 | 1 | 从系统内存逐层传入显卡 |
| CPU | 1 | 使用低显存脚本，无需 CUDA |

```bash
python infer_fast.py sprites/ --output results/ --batch-size 2 --skip-existing
```

```bash
python infer_low_vram.py sprites/ --output results/ --skip-existing
```

<details>
<summary>自定义权重、断点续跑与输入检查</summary>

- **权重位置**　用 `--weights models/isolift.safetensors` 指定其他目录下的权重。
- **批量大小**　4 GB 显卡请保持 `--batch-size 1`。多张同时推理遇到 CUDA 显存不足时，脚本会拆小批次重试。比较浮点结果时，请固定硬件和批量大小。
- **断点续跑**　`--skip-existing` 会跳过三份输出都存在的图片。脚本不会检查输入或权重是否变化。更换权重或修改原图后，请换输出目录或去掉此选项。
- **输入检查**　每张图至少要有一个 Alpha ≥ 128 的前景像素。遇到无效图片，脚本会报告错误并继续处理其余文件。只要有失败项，最终退出码就非零。

</details>

## 使用推理结果

输出保留输入的目录结构。例如，按上面的批量命令处理 `sprites/town/inn.png` 会得到三个文件。

```text
results/town/inn/
├── normal.png
├── height.png
└── geometry.npz
```

两张 PNG 预览图保留原始透明度，数值限制在可显示范围内。接入渲染器时，请从 **`geometry.npz`** 读取完整预测值，用 `alpha` 遮掉背景。

相机空间法线的 **+X 向右、+Y 向上、+Z 朝向观察者**。在这个视角下，朝上的水平面对应的理想法线约为 `(0, 0.866, 0.5)`。高度沿世界竖直方向度量，以物体最低可见点为零点。

<details>
<summary>数组形状、单位与 NumPy 读取示例</summary>

| 数组 | 形状 | 含义 |
| --- | --- | --- |
| `normal` | 3 × H × W | 相机空间 XYZ 着色法线 |
| `height` | 1 × H × W | 相对可见最低点的归一化高度，通常在 0 到 1 之间 |
| `scale_ratio` | 标量 | 预测高度跨度与前景包围盒长边之比 |
| `span_px` | 标量 | 以原图像素为单位的高度跨度 |
| `elevation_px` | 1 × H × W | `height × span_px` |
| `alpha` | H × W | 原图 uint8 透明度，其余数组均为 float32 |

```python
import numpy as np

with np.load("outputs/windmill/geometry.npz") as maps:
    foreground = maps["alpha"] >= 128
    z = maps["elevation_px"][0]
    print("Mean foreground elevation in pixels", z[foreground].mean())
```

把 `elevation_px` 乘以每个原图像素对应的世界长度，再加上物体的放置高度，即可得到世界高度。着色前，请将法线转换到渲染器使用的坐标系。

</details>

## 模型架构

![风车原画经过 RGB 编码器和单步 Transformer，得到法线、相对高度和尺度。](docs/model-architecture.png)

模型一次前向计算即可预测法线、相对高度和尺度比例。将比例乘以前景包围盒长边，就得到以原图像素为单位的高度跨度。计算包围盒时取 Alpha ≥ 128 的像素，首尾像素都计入长度。

### 适用范围

模型使用合成精灵图训练。单张图无法确定背面、绝对尺度或原画中已经画入的光照。细杆、半透明边缘和特殊视角需要人工检查。

<details>
<summary>不下载权重，检查模型结构并运行测试</summary>

```bash
python -m isolift.model
python -m unittest discover -s tests -v
```

第一条命令在 PyTorch meta 设备上构造完整网络，参数总数应为 4,010,941,509。测试还会运行随机初始化的小网络，核验输出和目录跑批。

</details>

## 许可证

代码和 H1 模型权重均使用 [Apache-2.0](LICENSE)。IsoLift 基于 Black Forest Labs 的 [FLUX.2 Klein Base 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) 改造，使用了 [Diffusers](https://github.com/huggingface/diffusers)。上游声明和改动说明见 [NOTICE](NOTICE)。
