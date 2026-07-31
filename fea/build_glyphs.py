#!/usr/bin/env python3
"""Build every glyph (default, encoded at its Unicode codepoint, plus all
named-but-unencoded contextual alternates) from
pipeline/vectorize/build/contextual_glyphs.json into a base OTF -- no
`calt` rules yet, those get compiled in separately afterward by
compile_font.py via fontTools.feaLib (glyph outlines are FontForge's job;
OpenType layout features are fontTools's, in this pipeline).

Must run under FontForge's own bundled Python:

    fontforge -lang=py -script fea/build_glyphs.py
"""
import json
import os
import sys

import fontforge

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from glyph_naming import safe_glyph_name  # noqa: E402

GLYPHS_PATH = os.path.join(SCRIPT_DIR, "..", "pipeline", "vectorize", "build", "contextual_glyphs.json")
OUT_PATH = os.path.join(SCRIPT_DIR, "build", "Izvod-Calt-base.otf")

EM = 1000
ASCENT = 800
DESCENT = 200


def main():
    with open(GLYPHS_PATH) as f:
        data = json.load(f)
    glyphs = data["glyphs"]
    letters = data["letters"]

    font = fontforge.font()
    font.encoding = "UnicodeFull"
    font.em = EM
    font.ascent = ASCENT
    font.descent = DESCENT
    font.fontname = "Izvod-Calt-base"
    font.familyname = "Izvod Calt base"
    font.fullname = "Izvod Calt base"
    font.version = "0.0.1"

    # Encoded default glyphs (one per letter, at its Unicode codepoint).
    default_glyph_name_by_letter = {letter: info["default"] for letter, info in letters.items()}
    used_default_names = set(default_glyph_name_by_letter.values())
    for letter, glyph_name in default_glyph_name_by_letter.items():
        entry = glyphs[glyph_name]
        glyph = font.createChar(ord(letter), safe_glyph_name(glyph_name))
        _draw(glyph, entry)

    # Unencoded alternate glyphs (named, not mapped to any codepoint).
    for glyph_name, entry in glyphs.items():
        if glyph_name in used_default_names:
            continue
        glyph = font.createChar(-1, safe_glyph_name(glyph_name))
        _draw(glyph, entry)

    space = font.createChar(ord(" "), "space")
    space.width = int(EM * 0.35)

    font.generate(OUT_PATH)
    print(f"wrote {OUT_PATH} with {len(glyphs)} glyphs ({len(default_glyph_name_by_letter)} encoded)")


def _draw(glyph, entry):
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
    pen = None

    glyph.correctDirection()
    glyph.removeOverlap()
    glyph.simplify()
    glyph.round()
    glyph.width = int(entry["advance_width"])


if __name__ == "__main__":
    main()
