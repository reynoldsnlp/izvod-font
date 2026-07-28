#!/usr/bin/env python3
"""Render sample text with the generated MVP font, for visual sanity-checking.

Usage: uv run pipeline/mvp/render_sample.py
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT_PATH = Path(__file__).parent / "build" / "Izvod-MVP.otf"
OUT_PATH = Path(__file__).parent / "build" / "sample_render.png"

LINES = [
    "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ",
    "абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
    "ИЗВОД извод",
    "МОСКВА РОССИЯ ЯЗЫК ПОЧЕРК",
    "москва россия язык почерк",
]

FONT_SIZE = 90


def main() -> None:
    font = ImageFont.truetype(str(FONT_PATH), FONT_SIZE)
    line_height = int(FONT_SIZE * 1.4)
    padding = 20

    widths = []
    dummy = Image.new("L", (1, 1))
    draw = ImageDraw.Draw(dummy)
    for line in LINES:
        bbox = draw.textbbox((0, 0), line, font=font)
        widths.append(bbox[2] - bbox[0])

    img_w = max(widths) + padding * 2
    img_h = line_height * len(LINES) + padding * 2
    img = Image.new("L", (img_w, img_h), 255)
    draw = ImageDraw.Draw(img)
    for i, line in enumerate(LINES):
        draw.text((padding, padding + i * line_height), line, font=font, fill=0)

    img.save(OUT_PATH)
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
