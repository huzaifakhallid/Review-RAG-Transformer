"""Tokenizer and vocabulary. Must stay identical to the notebook, or the saved weights stop matching."""
import re
from collections import Counter

SPECIAL_TOKENS = ["<PAD>", "<UNK>", "<CLS>", "<BOS>", "<EOS>", "<SEP>"]
PAD, UNK, CLS, BOS, EOS, SEP = range(6)
SENTIMENTS = ["Negative", "Neutral", "Positive"]
LENGTHS = ["Short", "Medium", "Long"]
LABEL_TOKENS = ["<SENT_NEG>", "<SENT_NEU>", "<SENT_POS>", "<LEN_SHORT>", "<LEN_MED>", "<LEN_LONG>"]
MIN_FREQ = 2


def tokenize(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9\s]", " ", text.lower()).split()


class Vocab:
    """Encoder ids come first; the decoder adds six label tokens at the end."""

    def __init__(self, train_texts: list[str]):
        counts = Counter(token for text in train_texts for token in tokenize(text))
        words = sorted(word for word, count in counts.items() if count >= MIN_FREQ)
        self.encoder_size = len(SPECIAL_TOKENS) + len(words)
        self.tokens = SPECIAL_TOKENS + words + LABEL_TOKENS
        self.ids = {token: i for i, token in enumerate(self.tokens)}

    def encode(self, text: str, limit: int) -> list[int]:
        return [self.ids.get(token, UNK) for token in tokenize(text)[:limit]]

    def decode(self, ids: list[int]) -> str:
        return " ".join(self.tokens[i] for i in ids)

    def prompt(self, review: str, sentiment: int, length: int, context: str | None) -> list[int]:
        """<BOS> review <SEP> labels <SEP> [retrieved review <SEP>]"""
        ids = [BOS, *self.encode(review, 35), SEP]
        ids += [self.encoder_size + sentiment, self.encoder_size + 3 + length, SEP]
        if context is not None:
            ids += [*self.encode(context, 25), SEP]
        return ids
