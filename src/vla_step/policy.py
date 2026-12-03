"""Assemble the encoders, fusion backbone, action queries, and action head into VLAPolicy."""

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor, nn

from .action import ACTION_DIM, denormalize_actions
from .attention import scaled_dot_product_attention
from .fusion import MultimodalFusion
from .language import LanguageEncoder, tokenize_instructions
from .vision import VisionEncoder, prepare_images


class PolicyOutput(NamedTuple):
    actions: Tensor
    readout_weights: Tensor
    fusion_weights: Tensor


class ActionQueryCrossAttention(nn.Module):
    """Query fused multimodal tokens (B, N, D) with K learnable action queries."""

    def __init__(self, token_dim: int = 128, num_heads: int = 4, horizon: int = 4):
        super().__init__()
        if horizon < 1:
            raise ValueError("horizon must be positive.")
        if num_heads < 1 or token_dim < 1 or token_dim % num_heads:
            raise ValueError("token_dim must be positive and divisible by num_heads.")

        self.token_dim = token_dim
        self.num_heads = num_heads
        self.head_dim = token_dim // num_heads
        self.horizon = horizon

        self.action_queries = nn.Parameter(torch.randn(1, horizon, token_dim) * 0.02)
        self.query = nn.Linear(token_dim, token_dim)
        self.key = nn.Linear(token_dim, token_dim)
        self.value = nn.Linear(token_dim, token_dim)
        self.output = nn.Linear(token_dim, token_dim)
        self.norm = nn.LayerNorm(token_dim)

    def forward(
        self,
        fused_tokens: Tensor,
        key_padding_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return per-step action features (B, K, D) and weights (B, heads, K, N)."""
        if fused_tokens.ndim != 3 or fused_tokens.shape[-1] != self.token_dim:
            raise ValueError(f"Expected fused_tokens with shape (B, N, {self.token_dim}).")

        batch, length, width = fused_tokens.shape
        # K 个可学习查询向同一批融合 Token 提问，各自提取对应时间步的决策特征。
        queries = self.action_queries.expand(batch, -1, -1)
        q = self.query(queries).reshape(batch, self.horizon, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.key(fused_tokens).reshape(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.value(fused_tokens).reshape(batch, length, self.num_heads, self.head_dim).transpose(1, 2)

        per_head, weights = scaled_dot_product_attention(q, k, v, key_padding_mask)
        merged = per_head.transpose(1, 2).reshape(batch, self.horizon, width)
        return self.norm(queries + self.output(merged)), weights


class ActionHead(nn.Module):
    """Map per-step action features (B, K, D) to continuous (B, K, 7) actions."""

    def __init__(self, token_dim: int = 128, action_dim: int = ACTION_DIM):
        super().__init__()
        if token_dim < 1 or action_dim < 1:
            raise ValueError("token_dim and action_dim must be positive.")
        self.token_dim = token_dim
        self.action_dim = action_dim
        self.net = nn.Sequential(
            nn.Linear(token_dim, token_dim),
            nn.GELU(),
            nn.Linear(token_dim, action_dim),
        )

    def forward(self, action_features: Tensor) -> Tensor:
        if action_features.ndim != 3 or action_features.shape[-1] != self.token_dim:
            raise ValueError(f"Expected action_features with shape (B, K, {self.token_dim}).")
        return self.net(action_features)


class VLAPolicy(nn.Module):
    """End-to-end Vision-Language-Action policy predicting normalized (B, K, 7) chunks."""

    def __init__(
        self,
        token_dim: int = 128,
        num_heads: int = 4,
        num_fusion_layers: int = 2,
        horizon: int = 4,
        max_text_length: int = 32,
    ):
        super().__init__()
        self.token_dim = token_dim
        self.horizon = horizon
        self.vision_encoder = VisionEncoder(token_dim=token_dim)
        self.language_encoder = LanguageEncoder(token_dim=token_dim, max_length=max_text_length)
        self.fusion = MultimodalFusion(
            token_dim=token_dim,
            num_heads=num_heads,
            num_layers=num_fusion_layers,
        )
        self.readout = ActionQueryCrossAttention(
            token_dim=token_dim,
            num_heads=num_heads,
            horizon=horizon,
        )
        self.action_head = ActionHead(token_dim=token_dim, action_dim=ACTION_DIM)

    def forward(
        self,
        images: Tensor,
        state: Tensor,
        token_ids: Tensor,
        language_padding_mask: Tensor,
    ) -> PolicyOutput:
        """Run all encoders, multimodal fusion, cross-attention readout, and action head."""
        vision_tokens = self.vision_encoder(images)
        language_tokens = self.language_encoder(token_ids)
        fused = self.fusion(vision_tokens, language_tokens, state, language_padding_mask)
        action_features, readout_weights = self.readout(fused.fused_tokens, fused.padding_mask)
        actions = self.action_head(action_features)
        return PolicyOutput(actions, readout_weights, fused.attn_weights)

    @torch.inference_mode()
    def predict_actions(
        self,
        images: np.ndarray | Tensor,
        state: np.ndarray | Tensor,
        instructions: str | Sequence[str],
        action_mean: np.ndarray,
        action_scale: np.ndarray,
        clip_range: tuple[float, float] | None = (-1.0, 1.0),
    ) -> np.ndarray:
        """Preprocess raw inputs, predict a chunk, and restore control scale (B, K, 7)."""
        device = next(self.parameters()).device
        pixels = prepare_images(images).to(device)

        if isinstance(state, np.ndarray):
            state_t = torch.from_numpy(state.astype(np.float32, copy=False))
        else:
            state_t = state.to(torch.float32)
        if state_t.ndim == 1:
            state_t = state_t.unsqueeze(0)
        state_t = state_t.to(device)

        instruction_list = [instructions] if isinstance(instructions, str) else list(instructions)
        token_ids, language_mask = tokenize_instructions(instruction_list)
        token_ids = token_ids.to(device)
        language_mask = language_mask.to(device)

        if not (pixels.shape[0] == state_t.shape[0] == token_ids.shape[0]):
            raise ValueError("Batch size mismatch among images, state, and instructions.")

        output = self.forward(pixels, state_t, token_ids, language_mask)
        restored = denormalize_actions(output.actions, action_mean, action_scale, clip_range=clip_range)
        return restored.cpu().numpy()
