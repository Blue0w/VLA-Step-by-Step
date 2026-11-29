# 第 04 章实验 · 从红杯画面到视觉 Token

## 预期效果

本实验分两步在 CPU 上运行，先用极简方块图看懂卷积在做什么，再接入第 03 章的红杯小样本画面，把 `128 × 128` 的相机图像变成 `8 × 8` 视觉 Token 网格：

| 实验 | 做什么 | 看什么 |
| --- | --- | --- |
| 用小图看懂卷积 | 生成一张黑底白方块的小图，用横向和竖向两个固定边缘核做卷积 | 并排显示原图、横边响应、竖边响应；移动方块位置，看响应位置怎么跟着变 |
| 红杯画面变 Token | 沿用第 03 章的 `demo_id` 和 `t` 读取 `128 × 128` 相机图，走完预处理和小 CNN | 对照每一步的张量形状，直到输出 `(B, 8, 8, D)` 与 `(B, 64, D)` |
| 网格对照与跨帧变化 | 在原图上叠画 `8 × 8` 网格，选中红杯或左盘附近的格子 `(row, col)`；再换一个 `t` 比较 | 查看选中格子对应的画面区域和特征向量，并观察机械臂移动前后的网格特征差分 |

## 在免费 Colab 上运行

1. [在 Colab 打开第 04 章 Notebook](https://colab.research.google.com/github/Blue0w/VLA-Step-by-Step/blob/main/chapters/04_vision/lab/colab.ipynb)，选择 CPU 运行时。
2. 点「运行全部」。先看方块和两张边缘响应图，再看红杯画面、视觉网格和选中位置的特征柱状图。
3. 在「动手试一试」里每次改一个参数，再重跑参数格和结果格。

| 可以改什么 | 改完看哪里 |
| --- | --- |
| `square_row` 和 `square_col` | 移动白色方块，对照横边、竖边的响应是否跟着移动 |
| `demo_id`、`t` 和 `compare_t` | 选同一条演示里的两个动作下标，比较它们执行前的观测。把两个下标设成相同值时，特征差分应全为零 |
| `row` 和 `col` | 行列从 0 到 7。黄色框会换位置，柱状图会显示该位置在两帧各自的 16 维向量 |

实验直接读取[第 03 章的红杯小样本](../03_dataset/media/libero90-red-mug-left-sample.hdf5)，在 CPU 上做前向计算和绘图，无需启动 MuJoCo。

## 在本地运行

用 Python 3.10–3.12，从仓库根目录安装依赖并运行。若本地还没装 PyTorch，可先安装 CPU 版。 [PyTorch 安装说明](https://pytorch.org/get-started/locally/)

```bash
python -m pip install "torch>=2.5,<3" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . -r chapters/04_vision/lab/requirements.txt
python chapters/04_vision/lab/demo.py
```

图表会保存为 `outputs/chapter04/edges.png` 和 `outputs/chapter04/tokens.png`。可以加 `--t 20 --compare-t -2 --row 3 --col 4` 调整所选画面和位置，也可以用 `--data` 指定同一格式的完整官方 HDF5。

## 后续章节怎么用

[`lab/demo.py`](lab/demo.py)负责读数据、打印形状和绘图。后续策略直接导入带注释的[视觉模块](../../src/vla_step/vision.py)，和本章共用同一套预处理与编码逻辑。

```python
from vla_step.vision import VisionEncoder, prepare_images

encoder = VisionEncoder(token_dim=128)
pixels = prepare_images(sample.image)  # (1, 3, 128, 128)
tokens = encoder(pixels)               # (1, 64, 128)
```

实验把 `token_dim` 设为 16，便于看柱状图。编码器沿行优先排 token，第 `row` 行第 `col` 列对应 `row * 8 + col`。后续注意力实验可以用这个顺序把视觉权重画回网格。
