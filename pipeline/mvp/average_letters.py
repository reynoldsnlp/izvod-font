#!/usr/bin/env python3
"""MVP glyph averaging: pixel-average many CoMNIST samples of each Cyrillic
letter into a representative raster, then binarize and export as PBM (for
potrace) plus a PNG preview.

CoMNIST's per-letter folders are NOT case-separated: contributors were shown
a single letter identity and apparently free to write it as either a
block-print capital or a looped cursive lowercase (confirmed by eye -- e.g.
the "Д" folder mixes rectangular uppercase "Д" with looped lowercase "д").
Averaging a folder wholesale blends two unrelated shapes together, which is
almost certainly why several letters (Г, Д, Ж, П, Ф) came out distorted in
the first MVP pass.

Since CoMNIST provides no per-image case label, we split each letter's
samples into two shape clusters via unsupervised k-means (on a downsampled
version of the normalized raster) before averaging each cluster separately.
k-means only tells us "these two groups look different", not which group is
upper/lower case -- that semantic label is assigned afterwards by a human
looking at CASE_ASSIGNMENT (see assign_case.py), since it requires
recognizing the shapes.

This is still deliberately simple (a threshold of the mean ink-density
image within each cluster, as in Anna Zhang's "Mean Hand") -- not the
elastic-shape-analysis (SRVF) method planned for the real, context-aware
Izvod pipeline (see pipeline/README.md).

Usage: uv run pipeline/mvp/average_letters.py
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.cluster import KMeans

REPO_ROOT = Path(__file__).resolve().parents[2]
COMNIST_DIR = REPO_ROOT / "data/raw/comnist/images/Cyrillic/Cyrillic"
OUT_DIR = Path(__file__).parent / "build" / "averaged"

# The 33-letter Russian alphabet (CoMNIST folder names are single uppercase
# Cyrillic characters; the dataset also contains a stray "I" folder that
# isn't a Russian letter, which we skip).
RUSSIAN_UPPER = list("АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ")

CANVAS_SIZE = 256
TARGET_SIZE = 200  # letter's longer side is scaled to this many px within the canvas
BBOX_ALPHA_THRESHOLD = 0.1  # alpha level above which a pixel counts as "ink" when cropping
AVERAGE_THRESHOLD = 0.35  # mean ink-density level above which a pixel is "ink" in the final glyph

CLUSTER_FEATURE_SIZE = 32  # downsample for clustering only; averaging stays full-res
N_CLUSTERS = 2
RANDOM_STATE = 0


def load_normalized_alpha(path: Path) -> np.ndarray:
    """Load a CoMNIST sample's alpha channel, crop to its ink bounding box,
    and paste it centered/scaled onto a fixed canvas so samples align."""
    im = Image.open(path)
    alpha = np.asarray(im.convert("RGBA"))[..., 3].astype(np.float32) / 255.0

    mask = alpha > BBOX_ALPHA_THRESHOLD
    if not mask.any():
        return np.zeros((CANVAS_SIZE, CANVAS_SIZE), dtype=np.float32)
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    top, bottom = np.where(rows)[0][[0, -1]]
    left, right = np.where(cols)[0][[0, -1]]
    cropped = alpha[top : bottom + 1, left : right + 1]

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


def load_letter_rasters(letter: str) -> np.ndarray:
    paths = sorted((COMNIST_DIR / letter).glob("*.png"))
    return np.stack([load_normalized_alpha(p) for p in paths])


def cluster_shapes(rasters: np.ndarray) -> np.ndarray:
    """Unsupervised 2-way split by shape, on a downsampled feature vector."""
    small = np.stack(
        [
            np.asarray(
                Image.fromarray((r * 255).astype(np.uint8)).resize(
                    (CLUSTER_FEATURE_SIZE, CLUSTER_FEATURE_SIZE), Image.LANCZOS
                )
            )
            for r in rasters
        ]
    )
    features = small.reshape(len(rasters), -1).astype(np.float64)
    km = KMeans(n_clusters=N_CLUSTERS, n_init=10, random_state=RANDOM_STATE)
    return km.fit_predict(features)


def save_group(letter: str, cluster_idx: int | str, rasters: np.ndarray) -> int:
    mean = rasters.mean(axis=0)
    binary = (mean >= AVERAGE_THRESHOLD).astype(np.uint8) * 255

    preview = Image.new("L", (CANVAS_SIZE * 2 + 10, CANVAS_SIZE), 255)
    preview.paste(Image.fromarray((mean * 255).astype(np.uint8)), (0, 0))
    preview.paste(Image.fromarray(255 - binary), (CANVAS_SIZE + 10, 0))
    preview.save(OUT_DIR / f"{letter}_{cluster_idx}_preview.png")

    pbm = Image.fromarray(255 - binary).convert("1")
    pbm.save(OUT_DIR / f"{letter}_{cluster_idx}.pbm")
    return len(rasters)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    counts = {}
    for letter in RUSSIAN_UPPER:
        rasters = load_letter_rasters(letter)
        labels = cluster_shapes(rasters)
        sizes = []
        for c in range(N_CLUSTERS):
            n = save_group(letter, c, rasters[labels == c])
            sizes.append(n)
        counts[letter] = sizes
        # Also save the full, unsplit average -- for letters where the two
        # clusters turn out to be the same shape (just stroke-style noise,
        # not a real case split; see case_assignment.py), this is a better
        # (more data, smoother) average than either cluster alone.
        save_group(letter, "all", rasters)
        print(f"{letter}: clusters {sizes} (of {len(rasters)} total)")

    with open(OUT_DIR / "cluster_counts.json", "w") as f:
        json.dump(counts, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
