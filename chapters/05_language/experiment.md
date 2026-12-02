# 第 05 章实验 · 把左右指令变成语言 Token

## 预期效果

本实验用三句文本走通分词、查词表、补齐、词嵌入与位置编码。前两句只差一个词，第三句展示短句怎么补齐。

```text
put the red mug on the left plate
put the red mug on the right plate
put the red mug
```

### 怎么读终端输出

1. `Vocab` 列出固定词表。两个 `the` 都是 ID `3`。
2. `token_ids` 和 `padding_mask` 都是 `(3, 8)`。前两句只有 `left`、`right` 的编号不同。第三句末尾补四个 `0`，对应的掩码都是 `True`。
3. `Trainable weights` 显示词嵌入表 `(10, 16)` 和位置嵌入表 `(32, 16)`。32 是编码器预留的位置数，本次取前 8 行。两张表都可以随策略训练，词嵌入表中的 `<pad>` 行固定为零。
4. 同一句里两个 `the` 分别在索引 `1`、`5`。比较 `word_emb`、`pos_emb` 和相加后的 `token`，每条向量打印前 6 维并四舍五入。加位置前两条词向量相同，余弦相似度为 `1.0000`，加上位置向量后两条输入向量不同。
5. `Language tokens (3, 8, 16)` 和 `Padding mask (3, 8)` 是第 06 章要接收的语言输入，对应第 04 章输出的视觉 token `(B, 64, D)`。

### 怎么看两张图

| 输出 | 看什么 |
| --- | --- |
| `tokens_and_mask.png` | 每一格都显示词、ID 和掩码。红蓝两格标出左右，绿色标出 `the`，灰色格是补出来的 `<pad>` |
| `embeddings_and_positions.png` | 从上往下看四组向量。先看 `left` 和 `right`，再看两个一模一样的 `the`，然后看两个位置向量，最后看逐元素相加的结果。八行共用同一个色标 |

## 在免费 Colab 上运行

1. [在 Colab 打开第 05 章 Notebook](https://colab.research.google.com/github/Blue0w/VLA-Step-by-Step/blob/main/chapters/05_language/lab/colab.ipynb)，选择 CPU 运行时并点「运行全部」。
2. 在「动手试一试」里把一个 `red` 换成 `crimson`，重跑参数格和结果格。图 1 会显示 `crimson → <unk>`、ID `1` 和 `mask False`。再改变第三句的长度，看看补齐格的数量。

图 2 始终用标准左盘句作对照，改写输入后仍能看到那两个 `the`。实验用固定随机种子的嵌入权重展示向量运算，训练留到第 08 章。运行只需要这几句文本、PyTorch 和 Matplotlib。

## 在本地运行

用 Python 3.10–3.12，从仓库根目录安装并运行。

```bash
python -m pip install -e . -r chapters/05_language/lab/requirements.txt
python chapters/05_language/lab/demo.py
```

两张图会保存到 `outputs/chapter05/`。也可以用 `--instructions` 传入自己的句子，每句用引号包起来。

```bash
python chapters/05_language/lab/demo.py --instructions "put the crimson mug on the left plate" "put the red mug"
```

## 后续章节怎么复用

[语言模块](../../src/vla_step/language.py)负责分词、补齐、嵌入和位置编码。[实验脚本](lab/demo.py)导入同一模块来打印结果和绘图。

```python
from vla_step.language import LanguageEncoder, tokenize_instructions

encoder = LanguageEncoder(token_dim=128)
token_ids, padding_mask = tokenize_instructions(["put the red mug on the left plate"])
language_tokens = encoder(token_ids)  # (1, 8, 128)
```

第 06 章将语言 token 与视觉 token 拼接，并用 `padding_mask` 屏蔽语言序列中的填充位置。

[返回本章笔记](语言编码.md) · [下一章：注意力与多模态融合](../06_attention/注意力与多模态融合.md)
