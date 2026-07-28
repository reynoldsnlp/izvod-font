#!/usr/bin/env python3
"""MVP font assembly: import each averaged/vectorized Cyrillic letter's SVG
outline into a glyph slot and generate a plain (no contextual/`calt` rules)
OTF, to validate the data -> raster -> vector -> font pipeline end to end.

This is a proof of concept, not the real Izvod release: CoMNIST is isolated
letters with no cursive joining, upper/lower case was recovered by
unsupervised clustering rather than real labels (see case_assignment.py),
and the naive bounding-box-centered averaging used upstream gives each
glyph an independent vertical position with no shared baseline logic, so
letters will not sit level with each other. See pipeline/README.md for the
real, context-aware pipeline this is meant to precede.

This must run under FontForge's own bundled Python (the `fontforge` module
is a compiled extension tied to the FontForge build, not pip-installable),
so it is the one script in this repo that does NOT run via `uv run`:

    fontforge -lang=py -script pipeline/mvp/build_font.py
"""
import os

import fontforge

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SVG_DIR = os.path.join(SCRIPT_DIR, "build", "svg")
OUT_PATH = os.path.join(SCRIPT_DIR, "build", "Izvod-MVP.otf")

RUSSIAN_UPPER = list("АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ")

EM = 1000
SIDE_BEARING = 40


def main():
    font = fontforge.font()
    font.encoding = "UnicodeFull"
    font.em = EM
    font.fontname = "Izvod-MVP"
    font.familyname = "Izvod MVP"
    font.fullname = "Izvod MVP"
    font.copyright = (
        "Proof-of-concept build, not the released Izvod font. "
        "Copyright (c) 2026 Robert Reynolds."
    )
    font.version = "0.0.1"

    for letter in RUSSIAN_UPPER:
        for case, codepoint in (("upper", ord(letter)), ("lower", ord(letter.lower()))):
            svg_path = os.path.join(SVG_DIR, f"{letter}_{case}.svg")
            glyph = font.createChar(codepoint)
            glyph.importOutlines(svg_path)
            # FontForge's SVG importer already scales potrace's output to
            # the font's em square (empirically ~600-700 units tall here, a
            # reasonable cap-height against ascent=800) -- no extra scaling.
            glyph.removeOverlap()
            glyph.left_side_bearing = SIDE_BEARING
            glyph.right_side_bearing = SIDE_BEARING
            glyph.round()

    # Space, so sample sentences can actually have word breaks.
    space = font.createChar(ord(" "), "space")
    space.width = EM // 3

    font.generate(OUT_PATH)
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
