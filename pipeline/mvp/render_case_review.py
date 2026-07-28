#!/usr/bin/env python3
"""Render both k-means clusters for every letter, side by side, so a human
can visually decide which cluster is uppercase vs lowercase (clustering only
knows the shapes differ, not which is which). Chunked into a few images
since 33 letters x 2 clusters is too tall for one comfortable screenshot.

Usage: uv run pipeline/mvp/render_case_review.py
"""
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

IN_DIR = Path(__file__).parent / "build" / "averaged"
OUT_DIR = Path(__file__).parent / "build"

RUSSIAN_UPPER = list("АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ")

CELL = 180
LABEL_H = 24
CHUNKS = 3


def main() -> None:
    counts = json.loads((IN_DIR / "cluster_counts.json").read_text())
    label_font = ImageFont.load_default()

    per_chunk = -(-len(RUSSIAN_UPPER) // CHUNKS)  # ceil
    for chunk_i in range(CHUNKS):
        letters = RUSSIAN_UPPER[chunk_i * per_chunk : (chunk_i + 1) * per_chunk]
        if not letters:
            continue
        img = Image.new("L", (CELL * 2 + 20, (CELL + LABEL_H) * len(letters)), 255)
        draw = ImageDraw.Draw(img)
        for row, letter in enumerate(letters):
            y0 = row * (CELL + LABEL_H)
            sizes = counts[letter]
            for c in range(2):
                x0 = c * (CELL + 20)
                pbm = Image.open(IN_DIR / f"{letter}_{c}.pbm").convert("L").resize((CELL, CELL))
                img.paste(pbm, (x0, y0 + LABEL_H))
                draw.text((x0, y0), f"{letter} c{c} n={sizes[c]}", font=label_font, fill=0)
        out_path = OUT_DIR / f"case_review_{chunk_i}.png"
        img.save(out_path)
        print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
