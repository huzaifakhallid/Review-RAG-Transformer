"""Measure search on held-out reviews. Writes results.json.

Each review is cut in half. The first half is the query, and the task is to find its second half among the
second halves of all the other reviews.
"""
import json

import numpy as np

from review_rag.data import ROOT, load_reviews, split
from review_rag.search import DENSE_WEIGHT, lexical_index, load_encoder
from review_rag.text import tokenize

MIN_TOKENS = 40


def metrics(scores: np.ndarray) -> dict[str, float]:
    """Ties count against us, so a score of zero for everything cannot look good."""
    ranks = (scores >= scores.diagonal()[:, None]).sum(1)
    return {
        "recall_at_1": float((ranks <= 1).mean()),
        "recall_at_10": float((ranks <= 10).mean()),
        "mrr": float((1 / ranks).mean()),
    }


def main() -> None:
    train, _, test = split(load_reviews())
    tokens = [t for t in map(tokenize, test.review_text) if len(t) >= MIN_TOKENS]
    queries, targets = [t[: len(t) // 2] for t in tokens], [t[len(t) // 2 :] for t in tokens]

    vectorizer = lexical_index().fit(train.review_text)
    by_words = [vectorizer.transform(" ".join(t) for t in side) for side in (queries, targets)]
    lexical = (by_words[0] @ by_words[1].T).toarray()
    vocab, encoder = load_encoder()
    by_meaning = [encoder.embed([vocab.encode(t) for t in side]).numpy() for side in (queries, targets)]
    dense = by_meaning[0] @ by_meaning[1].T

    results = {
        "reviews": len(tokens),
        "tfidf": metrics(lexical),
        "transformer": metrics(dense),
        "hybrid": metrics(lexical + DENSE_WEIGHT * dense),
    }
    output = json.dumps(results, indent=2)
    (ROOT / "results.json").write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
