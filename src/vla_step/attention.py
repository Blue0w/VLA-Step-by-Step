"""Scaled dot-product attention and the Transformer block used by the tutorial."""

import math

import torch
from torch import Tensor, nn


def scaled_dot_product_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    key_padding_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Return attention output and weights for (B, heads, length, channels) inputs."""
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("Expected Q, K, and V with shape (B, heads, length, channels).")
    # 每一行是一个 Query 对所有 Key 的分数，形状为 (B, heads, Q, K)。
    scores = query @ key.transpose(-2, -1) / math.sqrt(query.shape[-1])
    if key_padding_mask is None:
        weights = scores.softmax(dim=-1)
    else:
        if key_padding_mask.dtype != torch.bool or key_padding_mask.shape != (scores.shape[0], scores.shape[-1]):
            raise ValueError("Expected a boolean key padding mask with shape (B, K).")

        # (B, K) 扩成 (B, 1, 1, K)，同一批内的所有注意力头和 Query 都屏蔽对应的列。
        masked_keys = key_padding_mask[:, None, None, :]
        scores = scores.masked_fill(masked_keys, -torch.inf)
        # 如果某个样本所有 Key 都被屏蔽，先改成有限值，避免 Softmax(-inf, …) 产生 NaN。
        scores = scores.masked_fill(masked_keys.all(dim=-1, keepdim=True), 0.0)
        weights = scores.softmax(dim=-1).masked_fill(masked_keys, 0.0)

    # 用每个 Query 的一行权重混合所有 Value，得到这个 Query 的新向量。
    return weights @ value, weights


class MultiHeadSelfAttention(nn.Module):
    """Project one token sequence to Q, K, and V and run independent heads."""

    def __init__(self, token_dim: int, num_heads: int):
        super().__init__()
        if num_heads < 1 or token_dim < 1 or token_dim % num_heads:
            raise ValueError("token_dim must be positive and divisible by num_heads.")
        self.num_heads = num_heads
        self.head_dim = token_dim // num_heads
        self.query = nn.Linear(token_dim, token_dim)
        self.key = nn.Linear(token_dim, token_dim)
        self.value = nn.Linear(token_dim, token_dim)
        self.output = nn.Linear(token_dim, token_dim)

    def forward(self, tokens: Tensor, key_padding_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        batch, length, width = tokens.shape
        # 每套投影都读取同一序列，再把 D 个通道分到多个头中独立计算。
        query, key, value = (
            projection(tokens).reshape(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
            for projection in (self.query, self.key, self.value)
        )
        per_head, weights = scaled_dot_product_attention(query, key, value, key_padding_mask)
        # 把所有头拼回 (B, N, D)，再做一次线性映射，混合各头结果。
        merged = per_head.transpose(1, 2).reshape(batch, length, width)
        return self.output(merged), weights


class TransformerBlock(nn.Module):
    """Apply self-attention and a per-token FFN with post-norm residuals."""

    def __init__(self, token_dim: int, num_heads: int):
        super().__init__()
        self.attention = MultiHeadSelfAttention(token_dim, num_heads)
        self.attention_norm = nn.LayerNorm(token_dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(token_dim, 4 * token_dim),
            nn.GELU(),
            nn.Linear(4 * token_dim, token_dim),
        )
        self.ffn_norm = nn.LayerNorm(token_dim)

    def forward(self, tokens: Tensor, key_padding_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        update, weights = self.attention(tokens, key_padding_mask)
        # 两个子层都先做残差相加，再归一化。FFN 对每个 Token 独立使用同一套权重。
        tokens = self.attention_norm(tokens + update)
        return self.ffn_norm(tokens + self.feed_forward(tokens)), weights
