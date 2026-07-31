#!/usr/bin/env python3
"""Average each contextual bucket (pipeline/averaging/build/buckets.json)
into a single representative raster, the same way pipeline/mvp did for
CoMNIST (bbox-normalize each instance onto a common canvas, average ink
density, threshold) -- but now per (left, char, right) context bucket, on
real cursive handwriting instead of isolated print letters. See the README
for why the more statistically rigorous SRVF/elastic-curve approach was
deferred: letters with loops (о, а, в, ...) need multi-contour (outer +
hole) handling to average correctly, which raster averaging sidesteps for
free.

Usage: uv run pipeline/averaging/average_buckets.py
"""
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

LETTERS_DIR = Path(__file__).resolve().parents[1] / "segmentation" / "build" / "letters"
BUCKETS_PATH = Path(__file__).parent / "build" / "buckets.json"
OUT_DIR = Path(__file__).parent / "build" / "averaged"

CANVAS_SIZE = 220
TARGET_SIZE = 180  # longer side of the bbox-cropped instance is scaled to this many px
BBOX_THRESHOLD = 170  # grayscale value below which a pixel counts as "ink" when cropping to content
AVERAGE_THRESHOLD = 0.18  # mean ink-density level above which a pixel is "ink" in the final glyph
MAX_SAMPLES_PER_GROUP = 500  # huge unigram pools (e.g. "о": 139k instances) plateau well before this
RANDOM_SEED = 0


def load_normalized_ink(path: Path) -> np.ndarray | None:
    im = Image.open(path).convert("L")
    arr = np.asarray(im, dtype=np.float32)
    ink = np.clip((BBOX_THRESHOLD - arr) / BBOX_THRESHOLD, 0, None)  # 0 = background, >0 the darker the more ink
    if ink.max() <= 0:
        return None
    ink = ink / ink.max()

    mask = ink > 0.15
    if not mask.any():
        return None
    # Real notebook photos have text lines close together; crops occasionally
    # catch a stray mark bleeding in from the line above/below (confirmed by
    # eye), which blows up a plain any-pixel bounding box and, worse, badly
    # distorts the scale-to-fit-canvas factor since it's assumed to be one
    # letter's content. Only the largest connected component is real signal.
    labeled, n_components = ndimage.label(mask, structure=np.ones((3, 3)))
    sizes = ndimage.sum(mask, labeled, range(1, n_components + 1))
    main_mask = labeled == (np.argmax(sizes) + 1)
    rows = np.any(main_mask, axis=1)
    cols = np.any(main_mask, axis=0)
    top, bottom = np.where(rows)[0][[0, -1]]
    left, right = np.where(cols)[0][[0, -1]]
    cropped = ink[top : bottom + 1, left : right + 1]

    h, w = cropped.shape
    scale = TARGET_SIZE / max(h, w)
    new_h, new_w = max(1, round(h * scale)), max(1, round(w * scale))
    cropped_img = Image.fromarray((cropped * 255).astype(np.uint8), mode="L")
    resized = cropped_img.resize((new_w, new_h), Image.LANCZOS)

    canvas = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
    paste_x = (CANVAS_SIZE - new_w) // 2
    paste_y = (CANVAS_SIZE - new_h) // 2
    canvas.paste(resized, (paste_x, paste_y))
    return np.asarray(canvas).astype(np.float32) / 255.0


def average_group(members: list[dict], rng: random.Random) -> tuple[np.ndarray, int]:
    if len(members) > MAX_SAMPLES_PER_GROUP:
        members = rng.sample(members, MAX_SAMPLES_PER_GROUP)

    total = np.zeros((CANVAS_SIZE, CANVAS_SIZE), dtype=np.float64)
    n_used = 0
    for m in members:
        arr = load_normalized_ink(LETTERS_DIR / m["split"] / m["file"])
        if arr is None:
            continue
        total += arr
        n_used += 1
    if n_used == 0:
        return np.zeros((CANVAS_SIZE, CANVAS_SIZE), dtype=np.float64), 0
    return total / n_used, n_used


def main() -> None:
    with open(BUCKETS_PATH) as f:
        data = json.load(f)
    groups = data["groups"]
    print(f"{len(groups)} groups to average")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(RANDOM_SEED)

    for group_id, group in enumerate(groups):
        mean, n_used = average_group(group["members"], rng)
        binary = (mean >= AVERAGE_THRESHOLD).astype(np.uint8) * 255

        preview = Image.new("L", (CANVAS_SIZE * 2 + 10, CANVAS_SIZE), 255)
        preview.paste(Image.fromarray((mean * 255).astype(np.uint8)), (0, 0))
        preview.paste(Image.fromarray(255 - binary), (CANVAS_SIZE + 10, 0))
        preview.save(OUT_DIR / f"{group_id}_preview.png")

        pbm = Image.fromarray(255 - binary).convert("1")
        pbm.save(OUT_DIR / f"{group_id}.pbm")

        if group_id % 1000 == 0:
            print(f"group {group_id}/{len(groups)}: {group['source_level']}, {n_used} samples used")


if __name__ == "__main__":
    main()
