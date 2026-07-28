#!/usr/bin/env python3
"""MVP vectorization: shell out to the potrace CLI to trace the PBM raster
chosen for each letter's upper/lower slot (per case_assignment.CASE_SPLIT)
into an SVG outline ready for import into a font editor.

potrace is a system binary (not a Python package), so this step necessarily
runs outside the uv-managed venv -- everything else in the pipeline does not.

Usage: uv run pipeline/mvp/vectorize.py
"""
import subprocess
from pathlib import Path

from case_assignment import CASE_SPLIT

IN_DIR = Path(__file__).parent / "build" / "averaged"
OUT_DIR = Path(__file__).parent / "build" / "svg"


def trace(pbm: Path, svg: Path) -> None:
    subprocess.run(["potrace", "-s", "-o", str(svg), str(pbm)], check=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for letter, split in CASE_SPLIT.items():
        if split is None:
            upper_pbm = lower_pbm = IN_DIR / f"{letter}_all.pbm"
        else:
            upper_idx, lower_idx = split
            upper_pbm = IN_DIR / f"{letter}_{upper_idx}.pbm"
            lower_pbm = IN_DIR / f"{letter}_{lower_idx}.pbm"

        trace(upper_pbm, OUT_DIR / f"{letter}_upper.svg")
        trace(lower_pbm, OUT_DIR / f"{letter}_lower.svg")
        print(f"{letter}: wrote {letter}_upper.svg, {letter}_lower.svg")


if __name__ == "__main__":
    main()
