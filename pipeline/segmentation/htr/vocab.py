"""Character vocabulary for the CTC handwriting recognizer, built from the
actual school_notebooks_RU transcriptions (not just the 33-letter Cyrillic
alphabet -- real pages also contain punctuation, digits, and stray Latin
characters, all of which the recognizer needs to be able to emit).

Index 0 is reserved for the CTC blank token.

Usage: uv run pipeline/segmentation/htr/vocab.py   (rebuilds vocab.json)
"""
import json
from collections import Counter
from pathlib import Path

WORDS_DIR = Path(__file__).resolve().parents[1] / "build" / "school_notebooks" / "words"
VOCAB_PATH = Path(__file__).parent / "vocab.json"

BLANK = "<blank>"


def build_vocab(min_count: int = 1) -> list[str]:
    counter = Counter()
    for split in ["train", "val", "test"]:
        manifest = WORDS_DIR / f"manifest_{split}.jsonl"
        for line in manifest.open():
            counter.update(json.loads(line)["text"])
    chars = sorted(ch for ch, n in counter.items() if n >= min_count)
    return [BLANK] + chars


class Vocab:
    def __init__(self, chars: list[str]):
        self.chars = chars
        self.char_to_idx = {ch: i for i, ch in enumerate(chars)}
        self.blank_idx = self.char_to_idx[BLANK]

    def encode(self, text: str) -> list[int]:
        return [self.char_to_idx[ch] for ch in text if ch in self.char_to_idx]

    def decode(self, indices: list[int]) -> str:
        return "".join(self.chars[i] for i in indices if i != self.blank_idx)

    @property
    def size(self) -> int:
        return len(self.chars)

    @classmethod
    def load(cls, path: Path = VOCAB_PATH) -> "Vocab":
        with open(path) as f:
            return cls(json.load(f))

    def save(self, path: Path = VOCAB_PATH) -> None:
        with open(path, "w") as f:
            json.dump(self.chars, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    chars = build_vocab()
    vocab = Vocab(chars)
    vocab.save()
    print(f"wrote {VOCAB_PATH} with {vocab.size} entries (incl. blank)")
