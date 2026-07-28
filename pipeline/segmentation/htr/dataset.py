"""Dataset for CTC handwriting-recognition training on school_notebooks_RU
word crops: grayscale, resized to a fixed height (preserving aspect ratio),
padded to the batch's max width so variable-length words can be batched.
"""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from vocab import Vocab

WORDS_DIR = Path(__file__).resolve().parents[1] / "build" / "school_notebooks" / "words"

TARGET_HEIGHT = 32
MAX_WIDTH = 512  # words wider than this (after height-normalization) are truncated


class WordCropDataset(Dataset):
    def __init__(self, split: str, vocab: Vocab):
        self.split = split
        self.vocab = vocab
        self.manifest = [json.loads(l) for l in open(WORDS_DIR / f"manifest_{split}.jsonl")]

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, idx: int):
        entry = self.manifest[idx]
        im = Image.open(WORDS_DIR / self.split / entry["file"]).convert("L")
        w, h = im.size
        new_w = min(MAX_WIDTH, max(1, round(w * TARGET_HEIGHT / h)))
        im = im.resize((new_w, TARGET_HEIGHT), Image.BILINEAR)

        tensor = torch.from_numpy(np.asarray(im, dtype="float32")).unsqueeze(0)
        tensor = 1.0 - tensor / 255.0  # ink -> high value, background -> ~0

        labels = torch.tensor(self.vocab.encode(entry["text"]), dtype=torch.long)
        return tensor, labels


def collate_batch(batch):
    images, labels = zip(*batch)
    widths = torch.tensor([im.shape[-1] for im in images], dtype=torch.long)
    label_lengths = torch.tensor([len(l) for l in labels], dtype=torch.long)

    max_w = max(widths).item()
    padded = torch.zeros(len(images), 1, TARGET_HEIGHT, max_w)
    for i, im in enumerate(images):
        padded[i, :, :, : im.shape[-1]] = im

    flat_labels = torch.cat(labels)
    return padded, widths, flat_labels, label_lengths
