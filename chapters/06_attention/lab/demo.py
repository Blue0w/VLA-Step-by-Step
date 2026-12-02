"""Calculate attention by hand, then visualize it on the LIBERO red-mug sample."""

import argparse
import math
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import torch
from torch import Tensor

from vla_step.attention import scaled_dot_product_attention
from vla_step.dataset import make_sample
from vla_step.fusion import MultimodalFusion
from vla_step.language import LanguageEncoder, split_words, tokenize_instructions
from vla_step.vision import GRID_SIZE, VisionEncoder, prepare_images

matplotlib.use("Agg")
from matplotlib import pyplot as plt


SAMPLE_FILE = Path(__file__).resolve().parents[2] / "03_dataset/media/libero90-red-mug-left-sample.hdf5"
TOKEN_DIM = 16
NUM_HEADS = 4
VISUAL_COUNT = math.prod(GRID_SIZE)
WEIGHT_MAX = 0.03


def show_toy_attention(query_values: list[float], use_mask: bool) -> None:
    # 和笔记的手算图一样，只追踪一条 Query。候选顺序为左盘、红杯、背景和填充。
    query = torch.tensor(query_values, dtype=torch.float64).reshape(1, 1, 1, 2)
    key = torch.tensor([[2, 2], [2, 0], [1, -1], [3, 3]], dtype=query.dtype).reshape(1, 1, 4, 2)
    value = torch.tensor([[1, 0], [0, 1], [1, 1], [2, 2]], dtype=query.dtype).reshape(1, 1, 4, 2)
    pad = torch.tensor([[False, False, False, use_mask]])
    output, weights = scaled_dot_product_attention(query, key, value, pad)

    dots = (query @ key.transpose(-2, -1)).flatten()
    scaled = dots / math.sqrt(query.shape[-1])
    masked = scaled.masked_fill(pad[0], -torch.inf)
    weights = weights.flatten()
    contributions = weights[:, None] * value[0, 0]

    print("# 1. Hand calculation")
    print(f"Query: {query_values}  # toy padding mask is {'on' if use_mask else 'off'}")
    print("Candidate          Key    Q · K     Scaled     Masked     Weight     Weight × Value")
    for i, name in enumerate(("Left plate", "Red mug", "Background", "<pad>")):
        key_text = str(key[0, 0, i].to(torch.int).tolist())
        val_text = str(value[0, 0, i].to(torch.int).tolist())
        x, y = contributions[i].tolist()
        print(
            f"{name:<11} {key_text:>10} {dots[i]:>8.4f} {scaled[i]:>10.4f} "
            f"{masked[i]:>10.4f} {weights[i]:>10.4f}     {val_text} → [{x:.4f}, {y:.4f}]"
        )
    x, y = output.flatten().tolist()
    print(f"Sum of weights: {weights.sum():.4f}")
    print(f"Output vector: [{x:.4f}, {y:.4f}]")


def plot_attention_matrices(
    weights: Tensor, short_words: list[str], query_index: int, head: int, output: Path
) -> None:
    figure, axes = plt.subplots(
        1, 3, figsize=(13.8, 5.05), width_ratios=(1, 1, 1.04), layout="constrained"
    )
    language_end = weights.shape[-1] - 1
    for axis, matrix, title in zip(axes[:2], weights, ("Full instruction", "Short instruction")):
        axis.imshow(matrix, cmap="magma", vmin=0, vmax=WEIGHT_MAX, interpolation="nearest")
        for boundary in (VISUAL_COUNT - 0.5, language_end - 0.5):
            axis.axvline(boundary, color="white", alpha=0.7, linewidth=0.7)
            axis.axhline(boundary, color="white", alpha=0.7, linewidth=0.7)
        axis.set_title(f"{title} · {len(matrix)} × {len(matrix)}")
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_xlabel("Keys →")
    axes[0].set_ylabel("Queries ↓")
    axes[0].axhline(query_index, color="#5eead4", linewidth=1.1, linestyle="--")

    # 放大短句矩阵右下角。<pad> 列始终为零，即便放大后也只是深黑色。
    zoom = weights[1, VISUAL_COUNT:, VISUAL_COUNT:]
    heatmap = axes[2].imshow(zoom, cmap="magma", vmin=0, vmax=WEIGHT_MAX, interpolation="nearest")
    labels = short_words + ["<pad>"] * (len(zoom) - len(short_words) - 1) + ["state"]
    for boundary in range(len(labels) - 1):
        axes[2].axvline(boundary + 0.5, color="white", alpha=0.30, linewidth=0.65)
    axes[2].set_xticks(range(len(labels)), labels, rotation=53, ha="right", rotation_mode="anchor")
    axes[2].set_yticks(range(len(labels)), labels)
    for label in axes[2].get_xticklabels():
        if label.get_text() == "<pad>":
            label.set_color("#932c52")
    axes[2].set_title("Short · language + state")
    figure.colorbar(heatmap, ax=axes, shrink=0.8, extend="max", label="Attention weight")
    figure.suptitle(f"Head {head} · last fusion block")
    figure.savefig(output, dpi=140)
    plt.close(figure)


def plot_visual_attention(frame: np.ndarray, visual_weights: Tensor, title: str, output: Path) -> None:
    # 取同一行的前 64 个 Key，按 VisionEncoder 的行优先顺序铺回图上。
    grid = visual_weights.reshape(GRID_SIZE)
    height, width = GRID_SIZE
    extent = (0, width, height, 0)
    figure, axes = plt.subplots(1, 2, figsize=(8.7, 4.85), layout="constrained")
    for axis in axes:
        axis.imshow(frame, extent=extent)
        axis.set_xticks([])
        axis.set_yticks([])
    heatmap = axes[1].imshow(
        grid, extent=extent, cmap="magma", vmin=0, vmax=WEIGHT_MAX, alpha=0.63, interpolation="nearest"
    )
    for x in range(1, width):
        axes[1].axvline(x, linewidth=0.5, color="white", alpha=0.55)
    for y in range(1, height):
        axes[1].axhline(y, linewidth=0.5, color="white", alpha=0.55)
    axes[0].set_title("Red-mug scene · obs[19]")
    axes[1].set_title(title)
    figure.colorbar(heatmap, ax=axes[1], shrink=0.76, extend="max", label="Attention weight")
    figure.savefig(output, dpi=140)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", type=float, nargs=2, default=[1.0, 1.0])
    parser.add_argument("--toy-mask", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--short-instruction", default="put the red mug")
    parser.add_argument("--focus", default="left", help="A word from the full instruction, or state.")
    parser.add_argument("--head", type=int, choices=range(NUM_HEADS), default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/chapter06"))
    args = parser.parse_args()
    if not all(map(math.isfinite, args.query)):
        parser.error("--query must contain two finite numbers.")
    if not SAMPLE_FILE.is_file():
        parser.error(f"Could not find the Chapter 03 sample: {SAMPLE_FILE}")

    with h5py.File(SAMPLE_FILE, "r") as file:
        sample = make_sample(file["data/demo_0"], t=20, horizon=1)
    full_words = split_words(sample.instruction)
    focus = args.focus.lower().strip()
    if focus != "state" and focus not in full_words:
        parser.error(f"Choose --focus from: {', '.join(dict.fromkeys(full_words))}, state.")

    torch.manual_seed(0)  # 固定实验权重，方便比较只改一个参数前后的输出。
    vision_encoder = VisionEncoder(token_dim=TOKEN_DIM).eval()
    language_encoder = LanguageEncoder(token_dim=TOKEN_DIM).eval()
    fusion = MultimodalFusion(token_dim=TOKEN_DIM, num_heads=NUM_HEADS).eval()
    try:
        token_ids, language_mask = tokenize_instructions([sample.instruction, args.short_instruction])
        with torch.inference_mode():
            # 复制同一帧和状态，只改变语言输入，用来观察 padding 对注意力的影响。
            vision_tokens = vision_encoder(prepare_images(sample.image)).expand(2, -1, -1)
            language_tokens = language_encoder(token_ids)
            state = torch.from_numpy(sample.state).unsqueeze(0).expand(2, -1)
            result = fusion(vision_tokens, language_tokens, state, language_mask)
    except ValueError as error:
        parser.error(str(error))

    show_toy_attention(args.query, args.toy_mask)
    weights = result.attn_weights[:, args.head]
    query_index = weights.shape[-1] - 1 if focus == "state" else VISUAL_COUNT + full_words.index(focus)
    visual_weights = weights[0, query_index, :VISUAL_COUNT]
    short_pad_cols = result.padding_mask[1].nonzero(as_tuple=True)[0].tolist()

    print("\n# 2. Red-mug scene · same obs[19], two instructions")
    print(f"Full instruction:  {sample.instruction}")
    print(f"Short instruction: {args.short_instruction}")
    print(f"Vision tokens:   {tuple(vision_tokens.shape)}")
    print(f"Language tokens: {tuple(language_tokens.shape)}")
    print(f"State:           {tuple(state.shape)} → {tuple(result.fused_tokens[:, -1:].shape)}")
    print(f"Fused tokens:    {tuple(result.fused_tokens.shape)}")
    print(f"Joint mask:      {tuple(result.padding_mask.shape)}")
    print(f"Attention:       {tuple(result.attn_weights.shape)}  # (B, heads, queries, keys)")
    print(f"Short instruction <pad> columns: {short_pad_cols}")
    if short_pad_cols:
        padded_weights = result.attn_weights[1, :, :, short_pad_cols]
        print(f"Max absolute weight in those columns (all heads): {padded_weights.abs().max().item():.4f}")
    print(f"Overlay query: {focus} · index {query_index} · head {args.head}")
    print(f"Sum of its 64 visual weights: {visual_weights.sum().item():.4f}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_attention_matrices(
        weights, split_words(args.short_instruction), query_index, args.head, args.output_dir / "attention_matrix.png"
    )
    plot_visual_attention(
        sample.image, visual_weights, f"{focus} (query {query_index}) → visual keys · head {args.head}",
        args.output_dir / "visual_attention.png",
    )
    print(f"Saved both figures to {args.output_dir}")


if __name__ == "__main__":
    main()
