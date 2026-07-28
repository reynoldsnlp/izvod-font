#!/usr/bin/env python3
"""Extract character-level, in-context glyph crops from school_notebooks_RU
word images, using the trained CRNN + ctc-segmentation forced alignment
(align.py) to recover each character's pixel span within its word.

Each output crop is tagged with its left/right neighbor within the word
(None at word boundaries) -- this is the context-labeled data the real,
context-aware Izvod pipeline needs (see pipeline/README.md, stage 2:
contextual bucketing).

Alignment is done on the model's resized (32px-tall) input, then the
resulting column span is scaled back up to the *original* word-image
resolution before cropping, so letter crops keep full source detail rather
than the low-res recognizer input.

ctc-segmentation's per-character (start, end) is a narrow, fixed-width
*peak* location -- roughly where the model is most confident about that
character -- not a true segment boundary; every character comes back about
the same ~2-frame width regardless of its actual size on the page (visually
confirmed: raw crops using (start, end) directly were only 8-10px wide,
useless for glyph shapes). Instead we take each character's peak *center*
as an anchor point and place the actual crop boundaries at the midpoints
between consecutive anchors (image edges for the first/last character),
which gives full, non-overlapping coverage of the word image proportional
to real inter-character spacing.

Usage: uv run pipeline/segmentation/htr/extract_letters.py [--limit N] [--min-confidence F]
"""
import argparse
import json
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from align import align_word, load_model, make_config
from dataset import TARGET_HEIGHT
from vocab import Vocab

WORDS_DIR = Path(__file__).resolve().parents[1] / "build" / "school_notebooks" / "words"
CKPT_DIR = Path(__file__).parent.parent / "build" / "htr"
OUT_DIR = Path(__file__).parent.parent / "build" / "letters"

PADDING = 2  # px, in original-resolution units


def process_split(model, vocab, config, split: str, limit: int | None, min_confidence: float):
    manifest = [json.loads(l) for l in open(WORDS_DIR / f"manifest_{split}.jsonl")]
    if limit:
        manifest = manifest[:limit]

    out_split_dir = OUT_DIR / split
    out_split_dir.mkdir(parents=True, exist_ok=True)
    out_manifest_path = OUT_DIR / f"manifest_{split}.jsonl"

    n_written = 0
    n_words = 0
    with open(out_manifest_path, "w") as out_manifest:
        for entry in manifest:
            word_path = WORDS_DIR / split / entry["file"]
            text = entry["text"]

            try:
                segments = align_word(model, vocab, config, word_path, text)
            except Exception as e:
                print(f"skip {entry['file']!r} ({text!r}): {e}", file=sys.stderr)
                continue
            if not segments:
                continue
            n_words += 1

            src = Image.open(word_path).convert("L")
            orig_w, orig_h = src.size
            scale = TARGET_HEIGHT / orig_h  # same resize factor used before alignment

            chars = [s[0] for s in segments]
            anchors = [((start + end) / 2) / scale for _, start, end, _ in segments]
            boundaries = [0.0] + [(a + b) / 2 for a, b in zip(anchors, anchors[1:])] + [float(orig_w)]

            for i, (ch, _start, _end, score) in enumerate(segments):
                if score < min_confidence:
                    continue
                x0 = max(0, int(boundaries[i]) - PADDING)
                x1 = min(orig_w, int(boundaries[i + 1]) + PADDING)
                if x1 <= x0:
                    continue

                crop = src.crop((x0, 0, x1, orig_h))
                left = chars[i - 1] if i > 0 else None
                right = chars[i + 1] if i + 1 < len(chars) else None

                crop_name = f"{split}_{n_written}.png"
                crop.save(out_split_dir / crop_name)
                out_manifest.write(
                    json.dumps(
                        {
                            "file": crop_name,
                            "char": ch,
                            "left": left,
                            "right": right,
                            "confidence": score,
                            "source_word": entry["file"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                n_written += 1

    return n_words, n_written


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="max words per split (for testing)")
    parser.add_argument("--min-confidence", type=float, default=-8.0, help="drop low-confidence character alignments")
    parser.add_argument("--checkpoint", default="best.pt")
    args = parser.parse_args()

    vocab = Vocab.load()
    model = load_model(CKPT_DIR / args.checkpoint, vocab)
    config = make_config(vocab)

    for split in ["train", "val", "test"]:
        n_words, n_letters = process_split(model, vocab, config, split, args.limit, args.min_confidence)
        print(f"{split}: {n_words} words aligned -> {n_letters} letter crops")


if __name__ == "__main__":
    main()
