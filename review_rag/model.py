"""Transformer sentence encoder written from scratch. Post-norm, as in Vaswani et al. (2017)."""
import math

import torch
import torch.nn.functional as F
from torch import nn

from review_rag.text import PAD


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads, self.d_k = n_heads, d_model // n_heads
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        self.output = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        batch, length, d_model = x.shape
        q, k, v = (
            layer(x).view(batch, length, self.n_heads, self.d_k).transpose(1, 2)
            for layer in (self.query, self.key, self.value)
        )
        scores = (q @ k.transpose(-2, -1) / math.sqrt(self.d_k)).masked_fill(~mask[:, None, None], float("-inf"))
        attended = self.dropout(scores.softmax(-1)) @ v
        return self.output(attended.transpose(1, 2).reshape(batch, length, d_model))


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model)
        )
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        x = self.norm1(x + self.dropout(self.attention(x, mask)))
        return self.norm2(x + self.dropout(self.feed_forward(x)))


def positions(length: int, d_model: int) -> torch.Tensor:
    position = torch.arange(length, dtype=torch.float)[:, None]
    scale = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
    table = torch.zeros(length, d_model)
    table[:, 0::2], table[:, 1::2] = torch.sin(position * scale), torch.cos(position * scale)
    return table


class SentenceEncoder(nn.Module):
    """Turns token ids into one unit-length vector, so a dot product is a cosine similarity."""

    MAX_LEN = 64

    def __init__(self, vocab_size: int, d_model=128, n_heads=4, d_ff=256, layers=1, dropout=0.1):
        super().__init__()
        self.scale = math.sqrt(d_model)
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        nn.init.normal_(self.embedding.weight, std=1 / self.scale)
        self.register_buffer("positions", positions(self.MAX_LEN, d_model), persistent=False)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(Block(d_model, n_heads, d_ff, dropout) for _ in range(layers))
        self.pool = nn.Linear(d_model, 1)

    def forward(self, ids):
        mask = ids != PAD
        x = self.dropout(self.embedding(ids) * self.scale + self.positions[: ids.size(1)])
        for block in self.blocks:
            x = block(x, mask)
        weights = self.pool(x).squeeze(-1).masked_fill(~mask, float("-inf")).softmax(-1)
        return F.normalize((x * weights[..., None]).sum(1), dim=-1)

    def batch(self, sequences: list[list[int]]) -> torch.Tensor:
        """Encode id sequences, padded to the longest and cut at MAX_LEN."""
        tensors = [torch.tensor(ids[: self.MAX_LEN]) for ids in sequences]
        return self(nn.utils.rnn.pad_sequence(tensors, batch_first=True, padding_value=PAD))

    @torch.no_grad()
    def embed(self, sequences: list[list[int]]) -> torch.Tensor:
        self.eval()
        return torch.cat([self.batch(sequences[i : i + 256]) for i in range(0, len(sequences), 256)])
