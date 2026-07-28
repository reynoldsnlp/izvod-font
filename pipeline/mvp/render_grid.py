#!/usr/bin/env python3
"""Render each letter individually, labeled, in a grid -- unambiguous
per-glyph QA (the running-text sample can visually mislead due to
overlap/kerning between adjacent glyphs).

Usage: uv run pipeline/mvp/render_grid.py
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT_PATH = Path(__file__).parent / "build" / "Izvod-MVP.otf"
OUT_PATH = Path(__file__).parent / "build" / "letter_grid.png"

RUSSIAN_UPPER = list("АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ")

CELL_W = 200
CELL_H = 140
FONT_SIZE = 80
COLS = 6


def main() -> None:
    assert len(RUSSIAN_UPPER) == 33, len(RUSSIAN_UPPER)
    font = ImageFont.truetype(str(FONT_PATH), FONT_SIZE)
    label_font = ImageFont.load_default()

    rows = (len(RUSSIAN_UPPER) + COLS - 1) // COLS
    img = Image.new("L", (CELL_W * COLS, CELL_H * rows), 255)
    draw = ImageDraw.Draw(img)

    for i, letter in enumerate(RUSSIAN_UPPER):
        col, row = i % COLS, i // COLS
        x0, y0 = col * CELL_W, row * CELL_H
        draw.rectangle([x0, y0, x0 + CELL_W - 1, y0 + CELL_H - 1], outline=180)
        draw.text((x0 + 5, y0 + 5), f"U+{ord(letter):04X}/{ord(letter.lower()):04X}", font=label_font, fill=0)
        draw.text((x0 + 15, y0 + 30), f"{letter} {letter.lower()}", font=font, fill=0)

    img.save(OUT_PATH)
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
