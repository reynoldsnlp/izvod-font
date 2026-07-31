#!/usr/bin/env python3
"""Average each contextual bucket (pipeline/averaging/build/buckets.json)
via elastic shape analysis (SRVF): extract each instance's outer ink
contour, resample to a fixed point count, and compute the SRVF Karcher
mean -- a re-parametrization-invariant average that (unlike plain
pixel-averaging) genuinely converges to a crisp representative shape even
on real, high-variance cursive handwriting. See pipeline/README.md for the
empirical case this was necessary: raster averaging plateaued around
0.3-0.4 peak ink density regardless of bucket size, producing blobs with
merely correct rough topology; SRVF on the same data (e.g. the most common
trigram, "п" before "о", 10,925 instances) produces a clean, recognizable
double-hump cursive stroke.

Holes (loop letters like о/а/в): attempted and reverted for this pass. The
inner "hole" contour was registered via its own independent SRVF Karcher
mean, but since closed-curve SRVF search includes an arbitrary rotation,
the outer mean and hole mean don't land in a consistent shared orientation
-- overlaying them cut the hole in visibly the wrong place, actively
breaking otherwise-clean shapes. Properly fixing this means registering
outer+hole jointly (one shared rotation/scale, not two independent ones),
which is future work; for now every glyph -- including loop letters --
renders as a solid outer silhouette, holes uncut.

Usage: uv run pipeline/averaging/srvf_average_buckets.py
"""
import json
import random
import time
from pathlib import Path

import fdasrsf
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from skimage import measure

LETTERS_DIR = Path(__file__).resolve().parents[1] / "segmentation" / "build" / "letters"
BUCKETS_PATH = Path(__file__).parent / "build" / "buckets.json"
OUT_DIR = Path(__file__).parent / "build" / "srvf_averaged"

BBOX_THRESHOLD = 170  # grayscale value below which a pixel counts as ink
INK_FRACTION_THRESHOLD = 0.15  # relative to each instance's own peak ink density
N_POINTS = 30  # points per resampled curve -- speed/smoothness tradeoff, see README
MAX_SAMPLES_PER_GROUP = 50  # SRVF Karcher mean cost scales with curve count; plateaus well before this
MIN_CURVES = 3  # skip a group if fewer valid curves than this
CANVAS = 220
RANDOM_SEED = 0


def contour_area(contour: np.ndarray) -> float:
    y, x = contour[:, 0], contour[:, 1]
    return 0.5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def extract_outer_contour(path: Path) -> np.ndarray | None:
    im = Image.open(path).convert("L")
    arr = np.asarray(im, dtype=np.float32)
    ink = np.clip((BBOX_THRESHOLD - arr) / BBOX_THRESHOLD, 0, None)
    if ink.max() <= 0:
        return None
    mask = ink > INK_FRACTION_THRESHOLD * ink.max()
    if not mask.any():
        return None

    # Real notebook photos have text lines close together; occasionally a
    # stray mark from the line above/below bleeds into a crop. Only the
    # largest connected component is treated as this letter's real ink.
    labeled, n_components = ndimage.label(mask, structure=np.ones((3, 3)))
    sizes = ndimage.sum(mask, labeled, range(1, n_components + 1))
    main_mask = labeled == (np.argmax(sizes) + 1)

    contours = measure.find_contours(main_mask.astype(float), level=0.5)
    if not contours:
        return None
    return max(contours, key=contour_area)


def resample_contour(contour: np.ndarray, n: int = N_POINTS) -> np.ndarray | None:
    pts = contour[:, ::-1]  # (row, col) -> (x, y)
    d = np.sqrt(((pts - np.roll(pts, -1, axis=0)) ** 2).sum(axis=1))
    s = np.concatenate([[0], np.cumsum(d)])[:-1]
    total = s[-1] + d[-1]
    if total < 1e-6:
        return None
    targets = np.linspace(0, total, n, endpoint=False)
    xs = np.interp(targets, s, pts[:, 0], period=total)
    ys = np.interp(targets, s, pts[:, 1], period=total)
    return np.stack([xs, ys])


def srvf_mean(curves: list[np.ndarray]) -> np.ndarray | None:
    if len(curves) < MIN_CURVES:
        return None
    beta = np.stack(curves, axis=2)  # (2, N, K)
    crv = fdasrsf.fdacurve(beta, mode="C", N=N_POINTS)
    crv.karcher_mean(rotation=True, parallel=True)
    return crv.beta_mean  # (2, N)


def render(outer: np.ndarray, out_path: Path) -> None:
    xs, ys = outer[0], outer[1]
    x_min, y_min = xs.min(), ys.min()
    scale = (CANVAS - 40) / max(xs.max() - x_min, ys.max() - y_min, 1e-6)
    points = list(zip((xs - x_min) * scale + 20, (ys - y_min) * scale + 20))

    img = Image.new("L", (CANVAS, CANVAS), 255)
    ImageDraw.Draw(img).polygon(points, outline=0, fill=0)
    img.save(out_path)


def process_group(group: dict, rng: random.Random) -> dict:
    members = group["members"]
    if len(members) > MAX_SAMPLES_PER_GROUP:
        members = rng.sample(members, MAX_SAMPLES_PER_GROUP)

    curves = []
    for m in members:
        contour = extract_outer_contour(LETTERS_DIR / m["split"] / m["file"])
        if contour is None:
            continue
        resampled = resample_contour(contour)
        if resampled is not None:
            curves.append(resampled)

    return {"n_used": len(curves), "mean": srvf_mean(curves)}


def main() -> None:
    with open(BUCKETS_PATH) as f:
        data = json.load(f)
    groups = data["groups"]
    print(f"{len(groups)} groups to average via SRVF")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(RANDOM_SEED)

    t_start = time.time()
    for group_id, group in enumerate(groups):
        out_npy = OUT_DIR / f"{group_id}.npy"
        if out_npy.exists():
            continue  # resumable: skip already-processed groups
        try:
            result = process_group(group, rng)
        except Exception as e:
            print(f"group {group_id} failed: {e}", flush=True)
            continue

        if result["mean"] is None:
            print(f"group {group_id}: too few valid curves, skipped", flush=True)
            continue

        np.save(out_npy, result["mean"])
        render(result["mean"], OUT_DIR / f"{group_id}_preview.png")

        if group_id % 50 == 0:
            elapsed = time.time() - t_start
            rate = (group_id + 1) / max(elapsed, 1e-6)
            eta_min = (len(groups) - group_id - 1) / max(rate, 1e-6) / 60
            print(
                f"group {group_id}/{len(groups)} ({group['source_level']}, n_used={result['n_used']}) "
                f"elapsed={elapsed/60:.1f}min eta={eta_min:.1f}min",
                flush=True,
            )


if __name__ == "__main__":
    main()
