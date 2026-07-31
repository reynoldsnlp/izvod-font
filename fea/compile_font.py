#!/usr/bin/env python3
"""Compile the generated `calt` feature (fea/build/calt.fea) into the base
OTF built by build_glyphs.py (glyph outlines are FontForge's job; OpenType
layout features are fontTools's, in this pipeline) -- produces the final
contextual test font.

Usage: uv run fea/compile_font.py
"""
from pathlib import Path

from fontTools.feaLib.builder import addOpenTypeFeatures
from fontTools.ttLib import TTFont

BUILD_DIR = Path(__file__).parent / "build"
BASE_OTF = BUILD_DIR / "Izvod-Calt-base.otf"
FEA_PATH = BUILD_DIR / "calt.fea"
OUT_PATH = BUILD_DIR / "Izvod-Calt.otf"


def main() -> None:
    font = TTFont(str(BASE_OTF))
    addOpenTypeFeatures(font, str(FEA_PATH))
    font.save(str(OUT_PATH))
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
