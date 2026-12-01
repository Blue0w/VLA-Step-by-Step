"""Show how the red-mug instructions become language tokens."""

import argparse
from pathlib import Path

import matplotlib
import torch
from torch import Tensor
from torch.nn import functional as F

from vla_step.language import PAD_ID, UNK_ID, VOCAB, LanguageEncoder, split_words, tokenize_instructions

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle


DEFAULT_INSTRUCTIONS = (
    "put the red mug on the left plate",
    "put the red mug on the right plate",
    "put the red mug",
)
TOKEN_DIM = 16


def plot_tokens_and_mask(instructions: list[str], token_ids: Tensor, mask: Tensor, output: Path) -> None:
    batch_size, width = token_ids.shape
    colors = {
        "<pad>": "#e5e7eb", "<unk>": "#fde68a",
        "left": "#fecaca", "right": "#bfdbfe", "the": "#bbf7d0",
    }
    figure, axis = plt.subplots(
        figsize=(max(8, width * 1.25 + 1.7), max(3, batch_size * 0.9 + 1.15)), layout="constrained"
    )
    for row, instruction in enumerate(instructions):
        words = split_words(instruction)
        for col, (token_id, padded) in enumerate(zip(token_ids[row].tolist(), mask[row].tolist())):
            if token_id == PAD_ID:
                label = key = "<pad>"
            elif token_id == UNK_ID:
                key = "<unk>"
                label = f"{words[col]} → <unk>"
            else:
                label = key = words[col]
            axis.add_patch(
                Rectangle((col - 0.47, row - 0.44), 0.94, 0.88, color=colors.get(key, "#f1f5f9"))
            )
            axis.text(col, row, f"{label}\nID {token_id}\nmask {padded}", ha="center", va="center", fontsize=9)

    axis.set_xlim(-0.53, width - 0.47)
    axis.set_ylim(batch_size - 0.49, -0.51)
    axis.set_xticks(range(width))
    axis.xaxis.tick_top()
    axis.set_yticks(range(batch_size), [f"Instruction {i + 1}" for i in range(batch_size)])
    axis.tick_params(length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_title("Words, token IDs, and padding mask by position", pad=12)
    figure.savefig(output, dpi=140)
    plt.close(figure)


def plot_embeddings(vectors: Tensor, output: Path) -> None:
    # 所有行共用色标，两个 the 的词向量会显示成完全相同的颜色。
    labels = [
        "left · word embedding", "right · word embedding",
        "the @ 1 · before", "the @ 5 · before",
        "position[1]", "position[5]",
        "the @ 1 · after", "the @ 5 · after",
    ]
    figure, axis = plt.subplots(figsize=(11, 5), layout="constrained")
    limit = vectors.abs().max().item() or 1.0
    heatmap = axis.imshow(
        vectors, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto", interpolation="nearest"
    )
    for border in (1.5, 3.5, 5.5):
        axis.axhline(border, color="#ffffff", linewidth=3)
    axis.set_yticks(range(len(labels)), labels)
    axis.set_xticks(range(vectors.shape[1]))
    axis.set_xlabel("Vector dimension")
    axis.set_title("Word embedding + position embedding = language token")
    figure.colorbar(heatmap, ax=axis, label="Vector value")
    figure.savefig(output, dpi=140)
    plt.close(figure)


def show_position_example(encoder: LanguageEncoder) -> Tensor:
    # 这个对照始终用标准左盘句。修改实验输入后，也能看到同样两个 the 的对照。
    example_ids, _ = tokenize_instructions([DEFAULT_INSTRUCTIONS[0]])
    positions = [1, 5]
    words, position_vectors = encoder.embedding_components(example_ids)
    before = words[0, positions]
    offsets = position_vectors[positions]
    after = encoder(example_ids)[0, positions]
    left_right = encoder.token_embedding(torch.tensor([VOCAB["left"], VOCAB["right"]]))

    print("\n# 4. Compare the two occurrences of 'the' in the standard left-plate instruction")
    print(f"Instruction: {DEFAULT_INSTRUCTIONS[0]}  # positions start at 0")
    for index, position in enumerate(positions):
        print(f"the @ position {position}, ID {example_ids[0, position].item()}  # first 6 of {TOKEN_DIM} dimensions")
        for name, vector, explanation in (
            ("word_emb", before[index], "look up the word ID"),
            (f"pos_emb[{position}]", offsets[index], "look up the position"),
            ("token", after[index], "add word and position vectors element by element"),
        ):
            values = ", ".join(f"{value:+.4f}" for value in vector[:6].tolist())
            print(f"  {name:<10} [{values}]  # {explanation}")
    print(f"Cosine sim before: {F.cosine_similarity(before[0], before[1], dim=0).item():.4f}  # same word")
    print(f"Cosine sim after:  {F.cosine_similarity(after[0], after[1], dim=0).item():.4f}  # with positions")
    return torch.cat((left_right, before, offsets, after), dim=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instructions", nargs="+", default=list(DEFAULT_INSTRUCTIONS), help="Quote each sentence.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/chapter05"))
    args = parser.parse_args()

    torch.manual_seed(0)  # 固定本次演示的随机权重，便于重跑时比较。
    encoder = LanguageEncoder(token_dim=TOKEN_DIM).eval()
    try:
        token_ids, padding_mask = tokenize_instructions(args.instructions)
        with torch.inference_mode():
            tokens = encoder(token_ids)
    except ValueError as error:
        parser.error(str(error))

    print("# 1. Fixed vocabulary")
    print(f"Vocab: {VOCAB}  # word to ID")
    print("\n# 2. Token IDs and padding mask")
    print(f"token_ids {tuple(token_ids.shape)}, padding_mask {tuple(padding_mask.shape)}  # (B, L)")
    for i, (instruction, ids, mask) in enumerate(zip(args.instructions, token_ids.tolist(), padding_mask.tolist()), 1):
        print(f"Instruction {i}: {split_words(instruction)}  # split into words")
        print(f"  token_ids:    {ids}  # <pad> = 0, <unk> = 1")
        print(f"  padding_mask: {mask}  # True marks padding")

    print("\n# 3. Learnable embedding tables")
    print(
        f"Trainable weights: token_embedding {tuple(encoder.token_embedding.weight.shape)}, "
        f"position_embedding {tuple(encoder.position_embedding.weight.shape)}  # (rows, D)"
    )
    with torch.inference_mode():
        vectors = show_position_example(encoder)

    print("\n# 5. Inputs to the fusion layer")
    print(f"Language tokens: {tuple(tokens.shape)}  # (B, L, D)")
    print(f"Padding mask: {tuple(padding_mask.shape)}  # (B, L)")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_tokens_and_mask(args.instructions, token_ids, padding_mask, args.output_dir / "tokens_and_mask.png")
    plot_embeddings(vectors, args.output_dir / "embeddings_and_positions.png")
    print(f"Saved both figures to {args.output_dir}")


if __name__ == "__main__":
    main()
