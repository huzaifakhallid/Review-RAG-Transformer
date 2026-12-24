"""Transformer encoder and decoder written from scratch. Post-norm, as in Vaswani et al. (2017)."""
import math

import torch
import torch.nn.functional as F
from torch import nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        position = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        scale = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * scale)
        pe[:, 1::2] = torch.cos(position * scale)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, : x.size(1)])


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads, self.d_k = n_heads, d_model // n_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        batch, length, d_model = x.shape
        q, k, v = (
            proj(x).view(batch, length, self.n_heads, self.d_k).transpose(1, 2)
            for proj in (self.W_q, self.W_k, self.W_v)
        )
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_k)
        weights = self.dropout(F.softmax(scores.masked_fill(mask == 0, float("-inf")), dim=-1))
        return self.W_o((weights @ v).transpose(1, 2).reshape(batch, length, d_model))


def feed_forward(d_model: int, d_ff: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
        nn.Linear(d_ff, d_model), nn.Dropout(dropout),
    )


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.net = feed_forward(d_model, d_ff, dropout)

    def forward(self, x):
        return self.net(x)


class EncoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        x = self.norm1(x + self.drop(self.attn(x, mask)))
        return self.norm2(x + self.ffn(x))


class Encoder(nn.Module):
    def __init__(self, vocab: int, d_model: int, n_heads: int, d_ff: int, layers: int, max_len: int, dropout: float):
        super().__init__()
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList(EncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(layers))

    def forward(self, ids, mask):
        x = self.pos_enc(self.tok_emb(ids) * math.sqrt(self.d_model))
        for layer in self.layers:
            x = layer(x, mask)
        return x


class ReviewClassifier(nn.Module):
    """Shared encoder with one head for sentiment and one for review length."""

    MAX_LEN = 128

    def __init__(self, vocab: int, d_model=128, n_heads=4, d_ff=256, layers=3, dropout=0.2):
        super().__init__()
        self.encoder = Encoder(vocab, d_model, n_heads, d_ff, layers, self.MAX_LEN, dropout)
        self.sent_head, self.len_head = (
            nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model // 2, 3))
            for _ in range(2)
        )

    def forward(self, ids):
        mask = (ids != 0)[:, None, None, :]
        cls = self.encoder(ids, mask)[:, 0]
        return self.sent_head(cls), self.len_head(cls)


class DecoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = feed_forward(d_model, d_ff, dropout)
        self.n1, self.n2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)

    def forward(self, x, mask):
        x = self.n1(x + self.attn(x, mask))
        return self.n2(x + self.ffn(x))


class Decoder(nn.Module):
    MAX_LEN = 150

    def __init__(self, vocab: int, d_model=128, n_heads=4, d_ff=256, layers=2, dropout=0.2):
        super().__init__()
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoding(d_model, self.MAX_LEN, dropout)
        self.layers = nn.ModuleList(DecoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(layers))
        self.out_proj = nn.Linear(d_model, vocab)

    def forward(self, ids):
        mask = torch.tril(torch.ones(ids.size(1), ids.size(1), device=ids.device))[None, None]
        x = self.pos_enc(self.tok_emb(ids) * math.sqrt(self.d_model))
        for layer in self.layers:
            x = layer(x, mask)
        return self.out_proj(x)

    @torch.no_grad()
    def generate(self, prompt: list[int], eos: int, max_new: int = 40) -> list[int]:
        """Greedy decoding. Returns only the new tokens, without the prompt or <EOS>."""
        ids, new = torch.tensor([prompt]), []
        for _ in range(max_new):
            token = int(self(ids)[0, -1].argmax())
            if token == eos:
                break
            new.append(token)
            ids = torch.cat([ids, torch.tensor([[token]])], dim=1)
        return new
