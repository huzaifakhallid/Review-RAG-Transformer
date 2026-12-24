"""Tokenizer and vocabulary."""
import json
import re
from collections import Counter
from pathlib import Path

PAD, UNK = 0, 1
MIN_COUNT = 5


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class Vocab:
    def __init__(self, words: list[str]):
        self.words = words
        self.ids = {word: i for i, word in enumerate(words, start=2)}

    def __len__(self) -> int:
        return len(self.words) + 2

    def encode(self, tokens: list[str]) -> list[int]:
        return [self.ids.get(token, UNK) for token in tokens] or [UNK]

    @classmethod
    def build(cls, token_lists: list[list[str]]) -> "Vocab":
        counts = Counter(token for tokens in token_lists for token in tokens)
        return cls(sorted(word for word, count in counts.items() if count >= MIN_COUNT))

    @classmethod
    def load(cls, path: Path) -> "Vocab":
        return cls(json.loads(path.read_text()))

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.words))
