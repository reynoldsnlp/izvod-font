#!/usr/bin/env python3
"""Compute per-bucket scale/baseline statistics -- the information SRVF's
elastic registration necessarily discards (it's scale- and
position-invariant by design, which is exactly what lets it average
differently-sized, differently-positioned instances into one clean shape,
but that also means the resulting mean shape carries no information about
how tall this letter-in-context typically is, or where it sits vertically,
relative to *other* letters).

Each letter crop's height already equals its source word crop's full
height (only width was cropped, at the anchor-midpoint boundaries -- see
pipeline/segmentation/htr/extract_letters.py), so a letter's ink position
within its own crop is directly comparable to its position within the
original word: dividing by crop height normalizes away photo-to-photo
scale differences (different scans/photos at different zoom levels).

For each bucket this records:
- rel_top / rel_bottom: mean vertical extent of the ink, as a fraction of
  the word-crop height -- lets glyphs be sized/positioned consistently
  relative to each other (an ascender letter's rel_top will be smaller /
  higher on the page than an x-height letter's).
- rel_width: mean crop width as a fraction of the word-crop height -- a
  natural, context-specific advance-width proportion.

Usage: uv run pipeline/averaging/compute_scale_baseline.py
"""
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

LETTERS_DIR = Path(__file__).resolve().parents[1] / "segmentation" / "build" / "letters"
BUCKETS_PATH = Path(__file__).parent / "build" / "buckets.json"
OUT_PATH = Path(__file__).parent / "build" / "scale_baseline.json"

BBOX_THRESHOLD = 170
INK_FRACTION_THRESHOLD = 0.15
MAX_SAMPLES_PER_GROUP = 300  # cheap (no SRVF registration), can afford more than the shape step's 50
RANDOM_SEED = 0


def measure_instance(path: Path) -> dict | None:
    im = Image.open(path).convert("L")
    arr = np.asarray(im, dtype=np.float32)
    crop_h, crop_w = arr.shape
    ink = np.clip((BBOX_THRESHOLD - arr) / BBOX_THRESHOLD, 0, None)
    if ink.max() <= 0:
        return None
    mask = ink > INK_FRACTION_THRESHOLD * ink.max()
    if not mask.any():
        return None
    labeled, n_components = ndimage.label(mask, structure=np.ones((3, 3)))
    sizes = ndimage.sum(mask, labeled, range(1, n_components + 1))
    main_mask = labeled == (np.argmax(sizes) + 1)
    rows = np.any(main_mask, axis=1)
    top, bottom = np.where(rows)[0][[0, -1]]
    return {"rel_top": top / crop_h, "rel_bottom": bottom / crop_h, "rel_width": crop_w / crop_h}


def process_group(group: dict, rng: random.Random) -> dict | None:
    members = group["members"]
    if len(members) > MAX_SAMPLES_PER_GROUP:
        members = rng.sample(members, MAX_SAMPLES_PER_GROUP)

    stats = []
    for m in members:
        s = measure_instance(LETTERS_DIR / m["split"] / m["file"])
        if s is not None:
            stats.append(s)
    if not stats:
        return None

    return {
        "n": len(stats),
        "rel_top": float(np.mean([s["rel_top"] for s in stats])),
        "rel_bottom": float(np.mean([s["rel_bottom"] for s in stats])),
        "rel_width": float(np.mean([s["rel_width"] for s in stats])),
    }


def main() -> None:
    with open(BUCKETS_PATH) as f:
        data = json.load(f)
    groups = data["groups"]
    print(f"{len(groups)} groups to measure")

    rng = random.Random(RANDOM_SEED)
    results = {}
    for group_id, group in enumerate(groups):
        stats = process_group(group, rng)
        if stats is not None:
            results[str(group_id)] = stats
        if group_id % 1000 == 0:
            print(f"group {group_id}/{len(groups)}", flush=True)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(results, f)
    print(f"wrote stats for {len(results)}/{len(groups)} groups to {OUT_PATH}")


if __name__ == "__main__":
    main()
