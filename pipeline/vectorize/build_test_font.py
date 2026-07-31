#!/usr/bin/env python3
"""Build a first, non-contextual test font from the real SRVF-averaged
cursive shapes (pipeline/vectorize/build/test_font_glyphs.json) -- the
counterpart to pipeline/mvp/build_font.py, but using the actual real-corpus
pipeline's output instead of CoMNIST. No `calt` contextual substitution yet
(that's the next stage); this is one representative shape per letter, to
finally see the real pipeline's glyphs assembled into words.

Must run under FontForge's own bundled Python (the `fontforge` module is a
compiled extension, not pip-installable), so it does NOT run via `uv run`:

    fontforge -lang=py -script pipeline/vectorize/build_test_font.py
"""
import json
import os

import fontforge

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
GLYPHS_PATH = os.path.join(SCRIPT_DIR, "build", "test_font_glyphs.json")
OUT_PATH = os.path.join(SCRIPT_DIR, "build", "Izvod-Test.otf")

EM = 1000
ASCENT = 800
DESCENT = 200


def build_contour(points):
    c = fontforge.contour()
    for i, (x, y) in enumerate(points):
        if i == 0:
            c.moveTo(x, y)
        else:
            c.lineTo(x, y)
    c.closed = True
    return c


def main():
    with open(GLYPHS_PATH) as f:
        data = json.load(f)
    glyphs = data["glyphs"]

    font = fontforge.font()
    font.encoding = "UnicodeFull"
    font.em = EM
    font.ascent = ASCENT
    font.descent = DESCENT
    font.fontname = "Izvod-Test"
    font.familyname = "Izvod Test"
    font.fullname = "Izvod Test"
    font.copyright = (
        "Proof-of-concept build from real SRVF-averaged cursive data, not the released Izvod font. "
        "Copyright (c) 2026 Robert Reynolds."
    )
    font.version = "0.0.1"

    for letter, entry in glyphs.items():
        glyph = font.createChar(ord(letter))
        pen = glyph.glyphPen()
        pen.moveTo(tuple(entry["outer"][0]))
        for pt in entry["outer"][1:]:
            pen.lineTo(tuple(pt))
        pen.closePath()
        if "hole" in entry:
            pen.moveTo(tuple(entry["hole"][0]))
            for pt in entry["hole"][1:]:
                pen.lineTo(tuple(pt))
            pen.closePath()
        pen = None  # flush

        glyph.correctDirection()
        glyph.removeOverlap()
        glyph.simplify()
        glyph.round()
        glyph.width = int(entry["advance_width"])

    space = font.createChar(ord(" "), "space")
    space.width = int(EM * 0.35)

    font.generate(OUT_PATH)
    print(f"wrote {OUT_PATH} with {len(glyphs)} glyphs")


if __name__ == "__main__":
    main()
