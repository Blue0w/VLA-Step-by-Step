"""Assemble VLAPolicy end-to-end on CPU, check action scaling, and plot cross-attention."""

import argparse
import math
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import torch
from torch import Tensor

from vla_step.action import ActionChunkQueue, denormalize_actions, normalize_actions
from vla_step.dataset import ACTION_NAMES, action_statistics, make_sample, split_episodes
from vla_step.language import tokenize_instructions
from vla_step.policy import VLAPolicy
from vla_step.vision import GRID_SIZE, prepare_images

matplotlib.use("Agg")
from matplotlib import pyplot as plt


SAMPLE_FILE = Path(__file__).resolve().parents[2] / "03_dataset/media/libero90-red-mug-left-sample.hdf5"
LAB_TOKEN_DIM = 16
FULL_TOKEN_DIM = 128
NUM_HEADS = 4
VISUAL_COUNT = math.prod(GRID_SIZE)
WEIGHT_MAX = 0.03
INSTRUCTIONS = (
    "put the red mug on the left plate",
    "put the red mug on the right plate",
)


def count_parameters(module: torch.nn.Module) -> int:
    return sum(param.numel() for param in module.parameters())


def show_parameter_summary(lab_policy: VLAPolicy, horizon: int) -> None:
    full_policy = VLAPolicy(token_dim=FULL_TOKEN_DIM, num_heads=NUM_HEADS, horizon=horizon)
    modules = (
        ("vision_encoder", lab_policy.vision_encoder, full_policy.vision_encoder),
        ("language_encoder", lab_policy.language_encoder, full_policy.language_encoder),
        ("fusion", lab_policy.fusion, full_policy.fusion),
        ("readout (ActionQueries)", lab_policy.readout, full_policy.readout),
        ("action_head", lab_policy.action_head, full_policy.action_head),
    )
    print("# 1. Parameter counts by module")
    print(f"{'Module':<26} {'Lab (D=16)':>12} {'Full (D=128)':>14}")
    for name, lab_mod, full_mod in modules:
        print(f"{name:<26} {count_parameters(lab_mod):>12,} {count_parameters(full_mod):>14,}")
    print(f"{'Total':<26} {count_parameters(lab_policy):>12,} {count_parameters(full_policy):>14,}")


def plot_action_comparison(restored: np.ndarray, output: Path) -> None:
    horizon = restored.shape[1]
    steps = np.arange(1, horizon + 1)
    figure, axes = plt.subplots(2, 4, figsize=(13.0, 5.8), layout="constrained")
    flat_axes = axes.ravel()

    for idx, name in enumerate(ACTION_NAMES):
        axis = flat_axes[idx]
        axis.axhline(0.0, color="#cbd5e1", linewidth=1.0, linestyle="--")
        axis.plot(steps, restored[0, :, idx], marker="o", linewidth=2.0, color="#ef4444", label="Left plate")
        axis.plot(steps, restored[1, :, idx], marker="s", linewidth=2.0, color="#3b82f6", label="Right plate")
        axis.set_title(name)
        axis.set_xticks(steps)
        axis.set_ylim(-1.1, 1.1)
        axis.set_xlabel("Step k")
        axis.grid(alpha=0.25)

    handles, labels = flat_axes[0].get_legend_handles_labels()
    info_axis = flat_axes[-1]
    info_axis.axis("off")
    info_axis.legend(handles, labels, loc="center", frameon=True, fontsize=11)
    info_axis.text(
        0.5, 0.18,
        "Untrained random weights:\noutputs differ by instruction\nand are clipped to [-1, 1].",
        ha="center", va="center", transform=info_axis.transAxes, fontsize=9.5, color="#475569",
    )

    figure.suptitle(f"Predicted action chunk (K = {horizon}) · denormalized to [-1, 1]")
    figure.savefig(output, dpi=140)
    plt.close(figure)


def plot_query_attention(
    frame: np.ndarray,
    readout_weights: Tensor,
    head: int,
    output: Path,
) -> None:
    # 只取左盘指令样本（batch 0）选定注意力头上各个动作 Query 对 64 个视觉 Key 的权重。
    visual_weights = readout_weights[0, head, :, :VISUAL_COUNT]
    horizon = visual_weights.shape[0]
    height, width = GRID_SIZE
    extent = (0, width, height, 0)

    figure, axes = plt.subplots(
        1, horizon, figsize=(max(5.5, 3.0 * horizon + 1.2), 3.7), layout="constrained", squeeze=False
    )
    row_axes = axes[0]
    heatmap = None
    for step_idx, axis in enumerate(row_axes):
        grid = visual_weights[step_idx].reshape(GRID_SIZE)
        axis.imshow(frame, extent=extent)
        heatmap = axis.imshow(
            grid, extent=extent, cmap="magma", vmin=0.0, vmax=WEIGHT_MAX,
            alpha=0.63, interpolation="nearest",
        )
        for x in range(1, width):
            axis.axvline(x, linewidth=0.5, color="white", alpha=0.55)
        for y in range(1, height):
            axis.axhline(y, linewidth=0.5, color="white", alpha=0.55)
        axis.set_title(f"Action Query {step_idx + 1}\n(sum={grid.sum().item():.2f})")
        axis.set_xticks([])
        axis.set_yticks([])

    figure.colorbar(heatmap, ax=row_axes, shrink=0.82, extend="max", label="Cross-attention weight")
    figure.suptitle(f"Action queries → 8 × 8 visual keys · head {head} (untrained)")
    figure.savefig(output, dpi=140)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=SAMPLE_FILE)
    parser.add_argument("--demo-id", default="demo_0")
    parser.add_argument("--t", type=int, default=20, help="Action index for the sample frame.")
    parser.add_argument("--horizon", type=int, default=4, help="Action chunk length K.")
    parser.add_argument("--execute-steps", type=int, default=2, help="Steps buffered per prediction.")
    parser.add_argument("--head", type=int, choices=range(NUM_HEADS), default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/chapter07"))
    args = parser.parse_args()

    if args.horizon < 1:
        parser.error("--horizon must be positive.")
    if args.execute_steps < 1 or args.execute_steps > args.horizon:
        parser.error("--execute-steps must be between 1 and --horizon.")
    if not args.data.is_file():
        parser.error(f"Could not find HDF5 file: {args.data}")

    np.set_printoptions(precision=4, suppress=True)
    with h5py.File(args.data, "r") as file:
        data = file["data"]
        demo_ids = sorted(data.keys(), key=lambda key: int(key.split("_")[-1]))
        if args.demo_id not in demo_ids:
            parser.error(f"Choose --demo-id from: {', '.join(demo_ids)}.")
        demo = data[args.demo_id]
        total = len(demo["actions"])
        t = args.t if args.t >= 0 else total + args.t
        try:
            sample = make_sample(demo, t, args.horizon)
        except ValueError as error:
            parser.error(str(error))
        train_ids, _ = split_episodes(demo_ids)
        mean, scale = action_statistics(data, train_ids)

    torch.manual_seed(0)  # 固定实验权重，方便修改超参数前后比较。
    policy = VLAPolicy(
        token_dim=LAB_TOKEN_DIM,
        num_heads=NUM_HEADS,
        num_fusion_layers=2,
        horizon=args.horizon,
    ).eval()

    show_parameter_summary(policy, args.horizon)

    # 验证训练侧标准化与推理侧反归一化的往返一致性。
    norm_gt = normalize_actions(sample.actions, mean, scale)
    recovered_gt = denormalize_actions(norm_gt, mean, scale, clip_range=None)
    round_trip_err = float(np.max(np.abs(sample.actions - recovered_gt)))
    print("\n# 2. Action normalization & queue check")
    print(f"Train action mean:  {mean}")
    print(f"Train action scale: {scale}")
    print(f"Normalize → denormalize max error: {round_trip_err:.2e}")

    # 用同一帧画面和机械臂状态，对比左盘与右盘两条指令的前向输出。
    token_ids, language_mask = tokenize_instructions(INSTRUCTIONS)
    with torch.inference_mode():
        pixels = prepare_images(sample.image).expand(2, -1, -1, -1)
        state = torch.from_numpy(sample.state).unsqueeze(0).expand(2, -1)
        output = policy(pixels, state, token_ids, language_mask)
        restored = denormalize_actions(output.actions, mean, scale).cpu().numpy()

    print("\n# 3. End-to-end forward pass (same obs, left vs right instruction)")
    print(f"Raw RGB:            {sample.image.shape} → prepared {tuple(pixels.shape)}")
    print(f"State:              {tuple(state.shape)}")
    print(f"Token IDs:          {tuple(token_ids.shape)}")
    print(f"Readout weights:    {tuple(output.readout_weights.shape)}  # (B, heads, K, N)")
    print(f"Predicted norm:     {tuple(output.actions.shape)}")
    print(f"Left  chunk [-1,1]:\n{restored[0]}")
    print(f"Right chunk [-1,1]:\n{restored[1]}")
    print(f"Max diff |left - right|: {float(np.max(np.abs(restored[0] - restored[1]))):.4f}")

    # 演示 Receding Horizon：每次预测 K 步，只入队执行前 execute_steps 步。
    queue = ActionChunkQueue(execute_steps=args.execute_steps)
    queue.push(restored[0])
    popped = []
    while not queue.needs_prediction():
        popped.append(queue.pop())
    print(f"\n# 4. Receding-horizon buffer (K={args.horizon}, execute_steps={args.execute_steps})")
    print(f"Popped {len(popped)} steps before needing next prediction; step 1 = {popped[0]}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_action_comparison(restored, args.output_dir / "action_chunk_comparison.png")
    plot_query_attention(
        sample.image, output.readout_weights, args.head, args.output_dir / "action_query_attention.png"
    )
    print(f"\nSaved both figures to {args.output_dir}")


if __name__ == "__main__":
    main()
