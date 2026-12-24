"""Classify a review, retrieve similar ones, then generate an explanation."""
from dataclasses import dataclass
from pathlib import Path

import torch

from review_rag.model import Decoder, ReviewClassifier
from review_rag.retrieval import Match, Retriever
from review_rag.text import CLS, EOS, LENGTHS, PAD, SENTIMENTS, Vocab, tokenize

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Analysis:
    sentiment: str
    confidence: float
    length: str
    explanation: str
    sources: list[Match]


def load_decoder(path: Path, vocab: Vocab) -> Decoder:
    # Trained under nn.DataParallel, which prefixes every key with "module."
    state = torch.load(path, map_location="cpu", weights_only=True)
    decoder = Decoder(len(vocab.tokens))
    decoder.load_state_dict({key.removeprefix("module."): value for key, value in state.items()})
    return decoder.eval()


class Pipeline:
    def __init__(self, root: Path = ROOT):
        corpus = torch.load(root / "results/train_embeddings.pt", map_location="cpu", weights_only=True)
        self.vocab = Vocab(corpus["texts"])
        self.retriever = Retriever(corpus["texts"], corpus["sentiments"], corpus["categories"])
        self.classifier = ReviewClassifier(self.vocab.encoder_size)
        self.classifier.load_state_dict(
            torch.load(root / "models/encoder_best.pt", map_location="cpu", weights_only=True)
        )
        self.classifier.eval()
        self.decoder = load_decoder(root / "models/decoder_rag.pt", self.vocab)

    @torch.no_grad()
    def classify(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Sentiment and length probabilities, one row per text."""
        size = ReviewClassifier.MAX_LEN
        rows = [[CLS, *self.vocab.encode(text, size - 1)] for text in texts]
        ids = torch.tensor([row + [PAD] * (size - len(row)) for row in rows])
        sentiment, length = self.classifier(ids)
        return sentiment.softmax(-1), length.softmax(-1)

    def analyze(self, text: str, k: int = 3) -> Analysis:
        if not tokenize(text):
            raise ValueError("Review has no words to analyse")
        sentiment_probs, length_probs = self.classify([text])
        sentiment, length = int(sentiment_probs.argmax()), int(length_probs.argmax())
        sources = self.retriever.search(text, k)
        context = sources[0].text if sources else None
        generated = self.decoder.generate(self.vocab.prompt(text, sentiment, length, context), EOS)
        return Analysis(
            SENTIMENTS[sentiment], float(sentiment_probs.max()), LENGTHS[length], self.vocab.decode(generated), sources
        )
