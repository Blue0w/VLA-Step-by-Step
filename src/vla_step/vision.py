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
        images = images.unsqueeze(0)
    if images.ndim != 4 or images.shape[-1] != 3 or images.dtype != torch.uint8:
        raise ValueError("Expected uint8 RGB images with shape (H, W, 3) or (B, H, W, 3).")

    # 卷积需要通道在前。转成浮点后除以 255，保留三个 RGB 通道。
    pixels = images.permute(0, 3, 1, 2).contiguous().to(torch.float32).div(255)
    if pixels.shape[-2:] != (IMAGE_SIZE, IMAGE_SIZE):
        # 用同一个预处理接训练集的 128 像素画面和仿真中的 256 像素画面。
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

        channels = (3, max(1, token_dim // 8), max(1, token_dim // 4),
                    max(1, token_dim // 2), token_dim)
        # 每个卷积块把高和宽减半。四次之后，128 × 128 变成 8 × 8。
        self.stages = nn.Sequential(*[
            nn.Sequential(nn.Conv2d(input_channels, output_channels, 3, stride=2, padding=1), nn.ReLU())
            for input_channels, output_channels in zip(channels, channels[1:])
        ])

    def forward(self, images: Tensor) -> Tensor:
        if images.ndim != 4 or images.shape[1:] != (3, IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError("Expected prepared images with shape (B, 3, 128, 128).")
        feature_map = self.stages(images)
        # 先沿行优先顺序排出 64 个位置，再把每个位置的通道值放在最后一维。
        # 因此网格的 (row, col) 对应第 row * 8 + col 个 token。
        return feature_map.flatten(2).transpose(1, 2).contiguous()
