"""Train the encoder: two parts of the same review should be closer than parts of different reviews.

Run with: python -m review_rag.train
"""
import numpy as np
import torch
import torch.nn.functional as F

from review_rag.data import ROOT, SEED, load_reviews, split
from review_rag.model import SentenceEncoder
from review_rag.text import Vocab, tokenize

EPOCHS = 6
BATCH = 192
LEARNING_RATE = 1e-3
TEMPERATURE = 0.05
MIN_TOKENS = 16


def crop(ids: list[int], rng: np.random.Generator) -> list[int]:
    start = rng.integers(max(len(ids) - SentenceEncoder.MAX_LEN, 0) + 1)
    return ids[start : start + SentenceEncoder.MAX_LEN]


def pair(ids: list[int], rng: np.random.Generator) -> tuple[list[int], list[int]]:
    """Cut a review at a random point in its middle third."""
    cut = rng.integers(len(ids) // 3, 2 * len(ids) // 3 + 1)
    return crop(ids[:cut], rng), crop(ids[cut:], rng)


def train(encoder: SentenceEncoder, sequences: list[list[int]]) -> None:
    rng = np.random.default_rng(SEED)
    steps = len(sequences) // BATCH
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, LEARNING_RATE, total_steps=EPOCHS * steps, pct_start=0.1)
    same = torch.arange(BATCH)
    for epoch in range(EPOCHS):
        encoder.train()
        order, total = rng.permutation(len(sequences)), 0.0
        for step in range(steps):
            rows = order[step * BATCH : (step + 1) * BATCH]
            left, right = zip(*(pair(sequences[i], rng) for i in rows), strict=True)
            scores = encoder.batch(left) @ encoder.batch(right).T / TEMPERATURE
            loss = (F.cross_entropy(scores, same) + F.cross_entropy(scores.T, same)) / 2
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            total += loss.item()
        print(f"epoch {epoch + 1}/{EPOCHS}  loss {total / steps:.3f}", flush=True)


def main() -> None:
    torch.manual_seed(SEED)
    reviews = load_reviews()
    tokens = [tokenize(text) for text in split(reviews)[0].review_text]
    vocab = Vocab.build(tokens)
    encoder = SentenceEncoder(len(vocab))
    train(encoder, [vocab.encode(t) for t in tokens if len(t) >= MIN_TOKENS])

    models = ROOT / "models"
    models.mkdir(exist_ok=True)
    vocab.save(models / "vocab.json")
    torch.save(encoder.state_dict(), models / "encoder.pt")
    embeddings = encoder.embed([vocab.encode(tokenize(text)) for text in reviews.review_text])
    np.save(models / "embeddings.npy", embeddings.numpy().astype(np.float16))


if __name__ == "__main__":
    main()
