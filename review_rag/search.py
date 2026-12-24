"""Hybrid search: TF-IDF finds the same words, the transformer finds related meaning."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from review_rag.data import ROOT, load_reviews
from review_rag.model import SentenceEncoder
from review_rag.text import Vocab, tokenize

DENSE_WEIGHT = 0.3  # chosen on the validation split
STOP_WORDS = sorted({token for word in ENGLISH_STOP_WORDS for token in tokenize(word)})


@dataclass(frozen=True)
class Review:
    id: int
    text: str
    rating: int
    category: str
    score: float


def lexical_index() -> TfidfVectorizer:
    return TfidfVectorizer(
        tokenizer=tokenize, token_pattern=None, min_df=2, sublinear_tf=True, stop_words=STOP_WORDS, dtype=np.float32
    )


def load_encoder(root: Path = ROOT) -> tuple[Vocab, SentenceEncoder]:
    vocab = Vocab.load(root / "models/vocab.json")
    encoder = SentenceEncoder(len(vocab))
    encoder.load_state_dict(torch.load(root / "models/encoder.pt", map_location="cpu", weights_only=True))
    return vocab, encoder.eval()


class HybridSearch:
    def __init__(self, reviews: pd.DataFrame, vocab: Vocab, encoder: SentenceEncoder, embeddings: np.ndarray):
        if len(reviews) != len(embeddings):
            raise ValueError("Reviews and embeddings do not match. Run: python -m review_rag.train")
        self.reviews, self.vocab, self.encoder = reviews, vocab, encoder
        self.embeddings = embeddings.astype(np.float32)
        self.vectorizer = lexical_index()
        self.lexical = self.vectorizer.fit_transform(reviews.review_text)
        self.categories = reviews.category.to_numpy()

    @classmethod
    def load(cls, root: Path = ROOT) -> "HybridSearch":
        return cls(load_reviews(root), *load_encoder(root), np.load(root / "models/embeddings.npy"))

    def scores(self, query: str) -> np.ndarray:
        lexical = (self.lexical @ self.vectorizer.transform([query]).T).toarray().ravel()
        dense = self.embeddings @ self.encoder.embed([self.vocab.encode(tokenize(query))])[0].numpy()
        return lexical + DENSE_WEIGHT * dense

    def search(self, query: str, k: int, category: str | None = None) -> list[Review]:
        if not tokenize(query):
            raise ValueError("The query has no words")
        scores = self.scores(query)
        if category is not None:
            scores[self.categories != category] = -np.inf
        top = [int(i) for i in np.argsort(-scores, kind="stable")[:k] if np.isfinite(scores[i])]
        rows = self.reviews.iloc[top]
        return [
            Review(i, row.review_text, int(row.rating), row.category, float(scores[i]))
            for i, row in zip(top, rows.itertuples(), strict=True)
        ]
