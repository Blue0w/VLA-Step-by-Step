# 第 06 章实验 · 注意力计算与三模态融合

## 预期效果

本实验在 CPU 上运行。先用四个候选 Token 验算注意力，再对同一帧红杯画面和机械臂状态输入两句不同长度的指令。

| 实验 | 做什么 | 看什么 |
| --- | --- | --- |
| 极简 `Q/K/V` 与掩码验算 | 对左盘、红杯、背景和 `<pad>` 四个候选打印点积、缩放后的分数、加掩码后的分数、Softmax 权重和加权 Value | 默认输出约为 `[0.8133, 0.2321]`，权重之和显示为 `1.0000`，`<pad>` 的权重和贡献都为零 |
| 三模态拼接融合 | 复用第 03 章 `obs[19]` 的画面和 8 维状态，配上完整左盘指令和短句 `put the red mug` | 视觉 64 个、语言 8 个、状态 1 个，总计 73 个位置。融合输出为 `(2, 73, 16)`，注意力权重为 `(2, 4, 73, 73)` |
| 注意力权重画回红杯图 | 从完整指令的注意力矩阵选中一个词或 `state` 的 Query 行，取出它对前 64 个视觉 Key 的权重 | 按行优先顺序把 64 个权重排成 `8 × 8`，叠回原画面 |

### 怎么看两张图

- **`attention_matrix.png`** 并排展示完整指令和短句的 `73 × 73` 矩阵，行是 Query，列是 Key。右边放大短句的语言与状态区块。色标固定为 `0–0.03`，零权重显示为近黑色，超过上限的权重显示为同一种最亮色。短句的四列 `<pad>` 在所有头里都为零。
- **`visual_attention.png`** 把完整指令矩阵中虚线标出的一行取出来。左边是原图，右边是这一行前 64 项权重的叠图。实验用固定随机种子的模型，看图时先核对矩阵行和图像格子的对应关系。

掩码屏蔽的是 Key 所在的列。放大图保留了 `<pad>` 作为 Query 的行，融合模块会把这些位置的最终输出向量置零。

## 在免费 Colab 上运行

打开 [第 06 章 Colab Notebook](https://colab.research.google.com/github/Blue0w/VLA-Step-by-Step/blob/main/chapters/06_attention/lab/colab.ipynb)，选择 CPU 运行时并点「运行全部」。在「动手试一试」改一个参数，再重跑参数格和结果格。

| 参数 | 试着改成 | 观察什么 |
| --- | --- | --- |
| `use_toy_mask` | `False` | 保持默认 Query 和其他参数，算分最高的 `<pad>` 拿到最多权重。真实红杯实验的掩码始终启用 |
| `query` | `[1, -1]` | 左盘、红杯和背景的点积如何变化 |
| `short_instruction` | `"put the mug"` | 总长度仍为 73，放大图里多一列零权重 `<pad>` |
| `focus` | `"mug"` 或 `"state"` | 看词或状态 Token 对相同画面的注意力。`state` 默认是第 73 个位置，索引为 72 |
| `head` | `1` | 保持同一个 Query，切换到另一张权重矩阵。可以选 `0–3` |

## 在本地运行

用 Python 3.10–3.12，从仓库根目录运行。脚本直接读仓库里的第 03 章小样本。

```bash
python -m pip install -e . -r chapters/06_attention/lab/requirements.txt
python chapters/06_attention/lab/demo.py
python chapters/06_attention/lab/demo.py --no-toy-mask --short-instruction "put the mug" --focus state --head 1
```

两张图保存到 `outputs/chapter06/`。实验只做前向计算和绘图，直接复用第 04 章的 `VisionEncoder` 和第 05 章的 `LanguageEncoder`。

## 后续章节怎么复用

[`attention.py`](../../src/vla_step/attention.py) 实现缩放点积、多头自注意力和 Transformer 块。[`fusion.py`](../../src/vla_step/fusion.py) 加入状态、二维视觉位置和模态类型向量，再拼接三路 Token 和掩码。

```python
from vla_step.fusion import MultimodalFusion

fusion = MultimodalFusion(token_dim=128)
result = fusion(vision_tokens, language_tokens, state, language_padding_mask)
# result.fused_tokens 和 result.padding_mask 可以直接传给第 07 章的策略。
# result.attn_weights 保留最后一个融合块中每个头的权重，供可视化使用。
```
