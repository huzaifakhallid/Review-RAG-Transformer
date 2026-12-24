"""Recompute the README results from the saved weights. Writes results/evaluation.json."""
import json
import math
from collections import Counter

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.nn.functional import cross_entropy

from review_rag.pipeline import ROOT, Pipeline, load_decoder
from review_rag.text import EOS, SENTIMENTS, tokenize

K = 5
N_PERPLEXITY = 2000  # same test subset and batch size as the notebook
BATCH = 64

# Copied from the notebook: changing these changes the reference explanations.
STOPWORDS = set(
    """
    a about above after again all also although am an and are aren as at be because been before being below
    between both but by can could couldn d did didn do does doesn don during each even few for from further
    get got had has hasn have haven he here how however i if in into is isn it its just like ll m may me might
    more most much my no nor not of off on once one only or other our out over own re really s same shall she
    should shouldn so some still such t than that the them then there these they this those through to too two
    under up ve very was wasn we were weren when where while why will with would wouldn you your
    """.split()
)


def reference(text: str, rating: int, sentiment: int, length: int) -> str:
    """The notebook's template target. It depends only on the review and its rating."""
    content = Counter(word for word in tokenize(text) if word not in STOPWORDS and len(word) > 2)
    keywords = ", ".join(word for word, _ in content.most_common(4)) or "general terms"
    tone, detail = {
        2: ("positive and approving language", "satisfaction" if rating == 5 else "moderate approval"),
        0: ("critical and dissatisfied language", "strong dissatisfaction" if rating == 1 else "notable concerns"),
        1: ("mixed or balanced language", "ambivalent feelings"),
    }[sentiment]
    size = ["short", "medium", "long"][length]
    scope = ["brief feedback", "moderate detail", "extensive elaboration"][length]
    return (
        f"the review uses {tone} about {keywords} indicating {SENTIMENTS[sentiment].lower()} sentiment "
        f"with {detail} the {size} length suggests the reviewer provides {scope}"
    )


def classification(pipeline: Pipeline, test: dict) -> dict:
    batches = [test["texts"][i : i + BATCH] for i in range(0, len(test["texts"]), BATCH)]
    predicted = torch.cat([pipeline.classify(batch)[0].argmax(-1) for batch in batches]).tolist()
    return {
        "sentiment_accuracy": accuracy_score(test["sentiments"], predicted),
        "sentiment_macro_f1": f1_score(test["sentiments"], predicted, average="macro"),
        "always_positive_accuracy": accuracy_score(test["sentiments"], [2] * len(predicted)),
    }


def agreement(rows: list[list[int]], train: dict, test: dict) -> dict:
    """Share of retrieved reviews that match the query's category and sentiment."""
    result = {}
    for field in ("categories", "sentiments"):
        hits = [train[field][i] == test[field][query] for query, row in enumerate(rows) for i in row]
        result[field] = sum(hits) / len(hits)
    return result


@torch.no_grad()
def perplexity(decoder, vocab, test: dict, contexts: list[str] | None) -> float:
    losses = []
    for start in range(0, N_PERPLEXITY, BATCH):
        sequences = []
        for i in range(start, min(start + BATCH, N_PERPLEXITY)):
            text, sentiment, length = test["texts"][i], test["sentiments"][i], test["length_classes"][i]
            prompt = vocab.prompt(text, sentiment, length, contexts[i] if contexts else None)
            target = [*vocab.encode(reference(text, test["ratings"][i], sentiment, length), 40), EOS]
            sequences.append((prompt, target))
        size = max(len(prompt) + len(target) for prompt, target in sequences)
        ids = torch.zeros(len(sequences), size, dtype=torch.long)
        labels = torch.full_like(ids, -100)
        for row, (prompt, target) in enumerate(sequences):
            ids[row, : len(prompt) + len(target)] = torch.tensor(prompt + target)
            labels[row, len(prompt) : len(prompt) + len(target)] = torch.tensor(target)
        logits = decoder(ids[:, :-1])
        losses.append(cross_entropy(logits.flatten(0, 1), labels[:, 1:].flatten()).item())
    return math.exp(sum(losses) / len(losses))


def main() -> None:
    pipeline = Pipeline()
    train, test = (
        torch.load(ROOT / f"results/{split}_embeddings.pt", weights_only=True) for split in ("train", "test")
    )
    queries = torch.nn.functional.normalize(test["embeddings"], dim=-1)
    corpus = torch.nn.functional.normalize(train["embeddings"], dim=-1)
    by_embedding = (queries @ corpus.T).topk(K).indices.tolist()
    by_tfidf = [[match.id for match in pipeline.retriever.search(text, K)] for text in test["texts"]]
    generator = torch.Generator().manual_seed(42)
    by_chance = torch.randint(len(train["texts"]), (len(test["texts"]), K), generator=generator).tolist()

    no_rag = load_decoder(ROOT / "models/decoder_no_rag.pt", pipeline.vocab)
    embedding_context = [train["texts"][row[0]] for row in by_embedding]
    results = {
        "classification": classification(pipeline, test),
        f"retrieval_agreement_at_{K}": {
            "random": agreement(by_chance, train, test),
            "cls_embedding": agreement(by_embedding, train, test),
            "tfidf": agreement(by_tfidf, train, test),
        },
        "test_perplexity": {
            "no_rag": perplexity(no_rag, pipeline.vocab, test, None),
            "rag_with_cls_embedding": perplexity(pipeline.decoder, pipeline.vocab, test, embedding_context),
            "rag_with_tfidf": perplexity(
                pipeline.decoder,
                pipeline.vocab,
                test,
                [train["texts"][row[0]] if row else None for row in by_tfidf[:N_PERPLEXITY]],
            ),
        },
    }
    output = json.dumps(results, indent=2)
    (ROOT / "results/evaluation.json").write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
