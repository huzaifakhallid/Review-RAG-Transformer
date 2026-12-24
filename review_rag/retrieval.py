"""TF-IDF search over the training reviews.

The first version searched with the classifier's <CLS> embeddings. Those are trained to separate
sentiment, so they returned reviews with the same mood about unrelated products. See README, Results.
"""
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from review_rag.text import SENTIMENTS, tokenize


@dataclass(frozen=True)
class Match:
    id: int
    text: str
    sentiment: str
    category: str
    score: float


class Retriever:
    def __init__(self, texts: list[str], sentiments: list[int], categories: list[str]):
        self.texts, self.sentiments, self.categories = texts, sentiments, categories
        self.vectorizer = TfidfVectorizer(
            tokenizer=tokenize, token_pattern=None, min_df=2, sublinear_tf=True, stop_words="english"
        )
        self.index = self.vectorizer.fit_transform(texts)

    def search(self, query: str, k: int) -> list[Match]:
        """Best matches first. Reviews that share no words with the query are never returned."""
        scores = (self.index @ self.vectorizer.transform([query]).T).toarray().ravel()
        top = np.argsort(-scores, kind="stable")[:k]
        return [
            Match(int(i), self.texts[i], SENTIMENTS[self.sentiments[i]], self.categories[i], float(scores[i]))
            for i in top
            if scores[i] > 0
        ]
