"""Turn RGB observations into spatial tokens for the VLA policy."""

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F


IMAGE_SIZE = 128
GRID_SIZE = (8, 8)


def prepare_images(images: np.ndarray | Tensor) -> Tensor:
    """Convert uint8 RGB HWC/BHWC images to float32 BCHW input in [0, 1]."""
    if isinstance(images, np.ndarray):
        # 兼容翻转或裁剪得到的 NumPy 视图，保证 PyTorch 能安全读取。
        if not images.flags.c_contiguous or not images.flags.writeable:
            images = images.copy(order="C")
        images = torch.from_numpy(images)
    if images.ndim == 3:
        # 单张图片 (H, W, 3) 补上批次维，变成 (1, H, W, 3)，和成批输入统一处理。
        images = images.unsqueeze(0)
    if images.ndim != 4 or images.shape[-1] != 3 or images.dtype != torch.uint8:
        raise ValueError("Expected uint8 RGB images with shape (H, W, 3) or (B, H, W, 3).")

    # 卷积需要通道在前：(B, H, W, 3) → (B, 3, H, W)；转成 float32 后除以 255 缩放到 [0, 1]。
    pixels = images.permute(0, 3, 1, 2).contiguous().to(torch.float32).div(255)
    if pixels.shape[-2:] != (IMAGE_SIZE, IMAGE_SIZE):
        # 用同一个预处理接训练集的 128 像素画面和仿真中的 256 像素画面。
        # antialias=True 可在缩小高分辨率仿真图时减轻锯齿失真。
        pixels = F.interpolate(
            pixels, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear",
            align_corners=False, antialias=True,
        )
    return pixels


class VisionEncoder(nn.Module):
    """Encode prepared images as (B, 64, token_dim) visual tokens."""

    grid_size = GRID_SIZE

    def __init__(self, token_dim: int = 128):
        super().__init__()
        if token_dim < 1:
            raise ValueError("token_dim must be positive.")

        # 通道数从 RGB 的 3 通道逐层翻倍到 token_dim（例如 token_dim=128 时为 3→16→32→64→128）。
        channels = (3, max(1, token_dim // 8), max(1, token_dim // 4),
                    max(1, token_dim // 2), token_dim)
        # 每个卷积块把高和宽减半。四次之后，128 × 128 变成 8 × 8。
        # 细节：kernel_size=3 会在边缘吃掉像素，padding=1 在四周各补一圈 0 刚好抵消；
        # 配合 stride=2（隔一格采样一次），输出尺寸精确等于 floor((H + 2*1 - 3) / 2) + 1 = H // 2。
        # 每个卷积块里的卷积核厚度等于 input_channels，一次扫过当前所有输入通道后再接 ReLU 非线性激活。
        self.stages = nn.Sequential(*[
            nn.Sequential(nn.Conv2d(input_channels, output_channels, 3, stride=2, padding=1), nn.ReLU())
            for input_channels, output_channels in zip(channels, channels[1:])
        ])

    def forward(self, images: Tensor) -> Tensor:
        if images.ndim != 4 or images.shape[1:] != (3, IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError("Expected prepared images with shape (B, 3, 128, 128).")
        # feature_map 形状为 (B, token_dim, 8, 8)：共有 token_dim 张 8×8 的特征图。
        feature_map = self.stages(images)
        # 先 flatten(2) 把后两维 8×8 按行优先展平 → (B, token_dim, 64)；
        # 再 transpose(1, 2) 把通道维换到最后 → (B, 64, token_dim)，让每个位置成为一个特征向量。
        # 因此网格的 (row, col) 对应第 row * 8 + col 个 token。
        return feature_map.flatten(2).transpose(1, 2).contiguous()
