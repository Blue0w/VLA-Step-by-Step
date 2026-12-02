"""Fuse visual, language, and robot state tokens into a shared sequence."""

from typing import NamedTuple

import torch
from torch import Tensor, nn

from .attention import TransformerBlock
from .vision import GRID_SIZE


class FusionOutput(NamedTuple):
    fused_tokens: Tensor
    padding_mask: Tensor
    attn_weights: Tensor


class MultimodalFusion(nn.Module):
    """Fuse image-grid tokens and words with one token for the 8-D robot state."""

    def __init__(self, token_dim: int = 128, num_heads: int = 4, num_layers: int = 2):
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be positive.")
        self.blocks = nn.ModuleList(TransformerBlock(token_dim, num_heads) for _ in range(num_layers))
        self.token_dim = token_dim
        self.state_projection = nn.Linear(8, token_dim)
        self.vision_rows = nn.Embedding(GRID_SIZE[0], token_dim)
        self.vision_cols = nn.Embedding(GRID_SIZE[1], token_dim)
        self.modality = nn.Embedding(3, token_dim)

    def forward(
        self,
        vision_tokens: Tensor,
        language_tokens: Tensor,
        state: Tensor,
        language_padding_mask: Tensor,
    ) -> FusionOutput:
        """Return fused tokens, the joint mask, and last-block per-head weights."""
        height, width = GRID_SIZE
        if vision_tokens.ndim != 3 or vision_tokens.shape[1:] != (height * width, self.token_dim):
            raise ValueError(f"Expected vision tokens with shape (B, {height * width}, {self.token_dim}).")
        batch = vision_tokens.shape[0]
        if language_tokens.ndim != 3 or language_tokens.shape[0] != batch or language_tokens.shape[-1] != self.token_dim:
            raise ValueError(f"Expected language tokens with shape (B, L, {self.token_dim}).")
        if state.shape != (batch, 8):
            raise ValueError("Expected robot state with shape (B, 8).")
        if language_padding_mask.shape != language_tokens.shape[:2] or language_padding_mask.dtype != torch.bool:
            raise ValueError("Expected a boolean language padding mask with shape (B, L).")

        # 每格使用行向量 + 列向量，按第 04 章相同的行优先顺序展开。
        visual_positions = (self.vision_rows.weight[:, None, :] + self.vision_cols.weight[None, :, :]).flatten(0, 1)
        vision_type, language_type, state_type = self.modality.weight.unbind(0)
        vision = vision_tokens + visual_positions + vision_type
        language = language_tokens + language_type  # 第 05 章已加入词序位置。
        state_token = self.state_projection(state).unsqueeze(1) + state_type
        tokens = torch.cat((vision, language, state_token), dim=1)

        # 按视觉、语言、状态的同一顺序拼掩码。True 表示不能作为 Key 被读取。
        padding_mask = torch.cat((
            language_padding_mask.new_zeros((batch, height * width)),
            language_padding_mask,
            language_padding_mask.new_zeros((batch, 1)),
        ), dim=1)
        for block in self.blocks:
            tokens, weights = block(tokens, padding_mask)

        # Key 掩码屏蔽的是列。下游即使读取融合输出的填充行，也只会拿到零向量。
        tokens = tokens.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        return FusionOutput(tokens, padding_mask, weights)
