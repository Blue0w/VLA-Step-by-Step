"""Visualize fixed edge kernels and a CNN's spatial tokens on LIBERO frames."""

import argparse
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from vla_step.dataset import make_sample
from vla_step.vision import GRID_SIZE, VisionEncoder, prepare_images

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle


SAMPLE_FILE = Path(__file__).resolve().parents[2] / "03_dataset/media/libero90-red-mug-left-sample.hdf5"
CANVAS_SIZE = 24
SQUARE_SIZE = 8
LAB_TOKEN_DIM = 16


def plot_edges(row: int, col: int, output: Path) -> None:
    image = torch.zeros(CANVAS_SIZE, CANVAS_SIZE)
    image[row : row + SQUARE_SIZE, col : col + SQUARE_SIZE] = 1
    # 这两个手写的核对应笔记里的例子。每个核分别产生一张响应图。
    kernels = torch.tensor([
        [[1., 1., 1.], [0., 0., 0.], [-1., -1., -1.]],  # 横向边缘核：上正下负，专门响应水平边界
        [[1., 0., -1.], [1., 0., -1.], [1., 0., -1.]],  # 竖向边缘核：左正右负，专门响应垂直边界
    ])
    # F.conv2d 要求输入是 (B, C_in, H, W)、卷积核是 (C_out, C_in, kH, kW)。
    # image[None, None] 补出批次和通道维 → (1, 1, 24, 24)；kernels[:, None] 补出输入通道维 → (2, 1, 3, 3)。
    # 默认 stride=1，配合 padding=1 在四周补 1 圈 0，输出仍保持 24×24，边界像素与原图一一对齐。
    horizontal, vertical = F.conv2d(image[None, None], kernels[:, None], padding=1)[0]
    figure, axes = plt.subplots(1, 3, figsize=(9, 3), layout="constrained")
    axes[0].imshow(image, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[0].set_title("Input square")
    for axis, response, title in zip(
        axes[1:], (horizontal, vertical), ("Horizontal edges", "Vertical edges")
    ):
        heatmap = axis.imshow(response, cmap="RdBu_r", vmin=-3, vmax=3, interpolation="nearest")
        axis.set_title(title)
    for axis in axes:
        axis.set_axis_off()
    figure.colorbar(heatmap, ax=axes[1:], shrink=0.75, label="Signed response")
    figure.savefig(output, dpi=140)
    plt.close(figure)


def plot_tokens(frames: np.ndarray, steps: tuple[int, int], grid: Tensor, row: int, col: int, output: Path) -> None:
    height, width = grid.shape[1:3]
    extent = (0, width, height, 0)
    figure, axes = plt.subplot_mosaic(
        [["current", "compare", "difference"], ["vector", "vector", "vector"]],
        figsize=(11, 7), height_ratios=(2, 1), layout="constrained",
    )
    for name, frame, step in zip(("current", "compare"), frames, steps):
        axis = axes[name]
        axis.imshow(frame, extent=extent)
        axis.set_title(f"{name.capitalize()} · obs[{step - 1}]")
        for x in range(1, width):
            axis.axvline(x, color="white", alpha=0.45, linewidth=0.6)
        for y in range(1, height):
            axis.axhline(y, color="white", alpha=0.45, linewidth=0.6)
        axis.add_patch(Rectangle((col, row), 1, 1, fill=False, edgecolor="#ffd54a", linewidth=2))
        axis.set_xticks([])
        axis.set_yticks([])

    # 在相同位置比较两帧的向量。颜色越亮，表示这个格子的向量变化越大。
    # 沿最后一维（通道维 D）计算欧氏距离（L2 范数），把 (8, 8, D) 的差值压缩成 (8, 8) 的变化强度图。
    difference = torch.linalg.vector_norm(grid[1] - grid[0], dim=-1)
    max_change = difference.max().item()
    print(
        f"Max token change (L2): {max_change:.4g}"
        f"  # {grid.shape[1] * grid.shape[2]} 个格子里，两帧 {grid.shape[-1]} 维向量欧氏距离变化最大的一格"
    )
    heatmap = axes["difference"].imshow(
        difference, extent=extent, cmap="magma", interpolation="nearest",
        vmin=0, vmax=max_change or 1.0,
    )
    axes["difference"].set_title("Token change by position")
    axes["difference"].set_xticks([])
    axes["difference"].set_yticks([])
    figure.colorbar(heatmap, ax=axes["difference"], shrink=0.78, label="L2 difference")

    first, second = grid[:, row, col]
    channels = np.arange(len(first))
    axis = axes["vector"]
    axis.bar(channels - 0.2, first, 0.4, label=f"obs[{steps[0] - 1}]")
    axis.bar(channels + 0.2, second, 0.4, label=f"obs[{steps[1] - 1}]")
    axis.set_title(f"Token {row * width + col} · row {row}, col {col}")
    axis.set_xlabel("Feature channel")
    axis.set_ylabel("Value")
    axis.set_xticks(channels)
    axis.legend()
    figure.savefig(output, dpi=140)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=SAMPLE_FILE)
    parser.add_argument("--demo-id", default="demo_0")
    parser.add_argument("--t", type=int, default=20, help="Action index for the first observation.")
    parser.add_argument("--compare-t", type=int, default=-2, help="Action index for the second observation.")
    parser.add_argument("--row", type=int, choices=range(GRID_SIZE[0]), default=3)
    parser.add_argument("--col", type=int, choices=range(GRID_SIZE[1]), default=4)
    square_positions = range(CANVAS_SIZE - SQUARE_SIZE + 1)
    parser.add_argument("--square-row", type=int, choices=square_positions, metavar="0..16", default=5)
    parser.add_argument("--square-col", type=int, choices=square_positions, metavar="0..16", default=8)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/chapter04"))
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f"Could not find HDF5 file: {args.data}")

    with h5py.File(args.data, "r") as file:
        data = file["data"]
        if args.demo_id not in data:
            parser.error(f"Choose --demo-id from: {', '.join(sorted(data.keys()))}.")
        demo = data[args.demo_id]
        total = len(demo["actions"])
        t = args.t if args.t >= 0 else total + args.t
        compare_t = args.compare_t if args.compare_t >= 0 else total + args.compare_t
        try:
            # 继续使用第 03 章的时间对齐：动作 t 对应执行前的画面 obs[t-1]。
            frames = np.stack([make_sample(demo, step, horizon=1).image for step in (t, compare_t)])
        except ValueError as error:
            parser.error(str(error))

    torch.manual_seed(0)  # 固定实验的随机权重，让两次运行可以对照。
    encoder = VisionEncoder(token_dim=LAB_TOKEN_DIM).eval()
    pixels = prepare_images(frames)
    stage_shapes = []

    def record_shape(_stage, _inputs, output):
        stage_shapes.append(tuple(output.shape))

    # 使用实际模型的前向过程，同时记下每个卷积块的输出形状。
    hooks = [stage.register_forward_hook(record_shape) for stage in encoder.stages]
    with torch.inference_mode():
        tokens = encoder(pixels)
    for hook in hooks:
        hook.remove()
    # 把展平后的视觉 Token 序列 (B, 64, D) 还原成二维网格 (B, 8, 8, D)，方便按 (row, col) 画回原图。
    grid = tokens.reshape(len(frames), *encoder.grid_size, tokens.shape[-1])

    print(
        f"{args.demo_id}: obs[{t - 1}] → action {t}, obs[{compare_t - 1}] → action {compare_t}"
        f"  # 取动作 {t} 前与动作 {compare_t} 前的画面对照"
    )
    print(
        f"Raw RGB batch: {frames.shape} {frames.dtype}"
        f"  # 原始输入：{frames.shape[0]} 帧 × 高 {frames.shape[1]} × 宽 {frames.shape[2]} × {frames.shape[3]} 个 RGB 通道 (0–255)"
    )
    print(
        f"Prepared batch: {tuple(pixels.shape)} {pixels.dtype}"
        f"  # 预处理后：通道 {pixels.shape[1]} 移到前面 (CHW)，像素缩放到 [0, 1]"
    )
    for number, shape in enumerate(stage_shapes, start=1):
        print(f"Conv block {number}: {shape}  # 第 {number} 层：{shape[1]} 个卷积核，输出 {shape[1]} 张 {shape[2]}×{shape[3]} 特征图")
    print(
        f"Feature grid (B, H, W, D): {tuple(grid.shape)}"
        f"  # 网格视角：{grid.shape[0]} 帧 × {grid.shape[1]} 行 × {grid.shape[2]} 列 × 每格 {grid.shape[3]} 维"
    )
    print(
        f"Visual tokens (B, N, D): {tuple(tokens.shape)}"
        f"  # 序列接口：{tokens.shape[0]} 帧 × {tokens.shape[1]} 个视觉 Token × 每个 {tokens.shape[2]} 维"
    )
    print(
        f"Selected token {args.row * encoder.grid_size[1] + args.col} at ({args.row}, {args.col}):"
        f"  # 第 {args.row} 行第 {args.col} 列（两行分别对应两帧的 {tokens.shape[2]} 维向量，0.0000 为 ReLU 置零）"
    )
    print(grid[:, args.row, args.col])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_edges(args.square_row, args.square_col, args.output_dir / "edges.png")
    plot_tokens(frames, (t, compare_t), grid, args.row, args.col, args.output_dir / "tokens.png")
    print(f"Saved edge responses and visual tokens to {args.output_dir}")


if __name__ == "__main__":
    main()
