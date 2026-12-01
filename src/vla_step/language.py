"""Encode the tutorial's text instructions as language tokens for the VLA policy."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn


PAD_ID = 0
UNK_ID = 1
VOCAB = {
    word: index
    for index, word in enumerate(("<pad>", "<unk>", "put", "the", "red", "mug", "on", "left", "plate", "right"))
}


def split_words(instruction: str) -> list[str]:
    """Split an English instruction on whitespace after converting it to lowercase."""
    return instruction.lower().split()


def tokenize_instructions(instructions: Sequence[str]) -> tuple[Tensor, Tensor]:
    """Return token IDs and a padding mask, both with shape (B, L)."""
    if isinstance(instructions, str) or not instructions:
        raise ValueError("Pass a non-empty sequence of instruction strings.")

    words = [split_words(instruction) for instruction in instructions]
    if not all(words):
        raise ValueError("Each instruction must contain at least one word.")

    # L 取当前批次最长句子的词数。短句右侧补 <pad>，词表外的词用 <unk>。
    length = max(map(len, words))
    token_ids = torch.full((len(words), length), PAD_ID, dtype=torch.long)
    for row, sentence in enumerate(words):
        ids = [VOCAB.get(word, UNK_ID) if word != "<pad>" else UNK_ID for word in sentence]
        token_ids[row, :len(ids)] = torch.tensor(ids, dtype=torch.long)

    # True 表示对应位置应被注意力屏蔽。<unk> 仍然是句子里的有效位置。
    return token_ids, token_ids.eq(PAD_ID)


class LanguageEncoder(nn.Module):
    """Map token IDs (B, L) to language tokens (B, L, D)."""

    def __init__(self, token_dim: int = 128, max_length: int = 32):
        super().__init__()
        if token_dim < 1 or max_length < 1:
            raise ValueError("token_dim and max_length must be positive.")

        # 两张表都可以随策略训练。词表的 <pad> 行由 padding_idx 固定为零。
        self.token_embedding = nn.Embedding(len(VOCAB), token_dim, padding_idx=PAD_ID)
        self.position_embedding = nn.Embedding(max_length, token_dim)

    def embedding_components(self, token_ids: Tensor) -> tuple[Tensor, Tensor]:
        """Return the word vectors (B, L, D) and position vectors (L, D)."""
        if token_ids.ndim != 2 or not 1 <= token_ids.shape[1] <= self.position_embedding.num_embeddings:
            raise ValueError(
                f"Expected token IDs (B, L) with 1 <= L <= {self.position_embedding.num_embeddings}."
            )

        # 同一个词在任意位置查同一行词向量。同一个位置也总是查同一行位置向量。
        positions = torch.arange(token_ids.shape[1], device=token_ids.device)
        return self.token_embedding(token_ids), self.position_embedding(positions)

    def forward(self, token_ids: Tensor) -> Tensor:
        word_vectors, position_vectors = self.embedding_components(token_ids)
        # (L, D) 的位置向量加到批次中的每个句子上，输出仍是 (B, L, D)。
        # <pad> 加上位置向量后也可能有数值，所以融合时仍要传入 padding_mask。
        return word_vectors + position_vectors
