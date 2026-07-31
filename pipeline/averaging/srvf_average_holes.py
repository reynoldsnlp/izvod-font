#!/usr/bin/env python3
"""Add correctly-positioned holes to loop letters (о, а, в, р, ф, ъ, ы, ь, ...)
in the SRVF-averaged glyphs, superseding the outer-only result from
srvf_average_buckets.py for just this ~30% subset of groups.

The earlier attempt at this (see srvf_average_buckets.py's docstring)
independently ran SRVF's closed-curve Karcher mean on outer and hole
contours; since that search includes an arbitrary rotation, the two means
landed in uncoordinated orientations, and overlaying them cut the hole in
the wrong place. Fixed two ways here:
- `rotation=False` for both outer and hole registration, since these
  letters are already consistently upright in the source data (real
  handwriting on a page) -- there's no need to search for a rotation, and
  not searching keeps outer and hole in the same frame.
- The hole's *position and size relative to the outer shape* is measured
  directly from each instance's raw (pre-SRVF) contours -- centroid offset
  and scale ratio, both normalized by the outer shape's own scale -- and
  averaged separately, since SRVF's registration only tells us the mean
  *shape* of each curve set, not how they relate to each other spatially.

Usage: uv run pipeline/averaging/srvf_average_holes.py
"""
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from srvf_average_buckets import (
    BUCKETS_PATH,
    LETTERS_DIR,
    MAX_SAMPLES_PER_GROUP,
    MIN_CURVES,
    RANDOM_SEED,
    contour_area,
    extract_outer_contour,
    resample_contour,
    srvf_mean,
)
from scipy import ndimage
from skimage import measure
from shapely.geometry import Polygon
import fdasrsf

# The hole is registered independently of the outer shape via its own SRVF
# Karcher mean, so its "compactness" doesn't reliably correspond to the
# outer's -- naive recombination sometimes produces a degenerate result
# (the hole polygon crossing outside the outer and back, fragmenting it).
# Only accept the cut if it yields a single well-formed remaining piece
# removing a plausible fraction of the outer's area; otherwise fall back
# to the solid silhouette (empirically ~1/3 of loop-letter buckets pass).
MIN_REMOVED_FRACTION = 0.15
MAX_REMOVED_FRACTION = 0.75

BBOX_THRESHOLD = 170
INK_FRACTION_THRESHOLD = 0.15
HOLE_MIN_AREA_FRACTION = 0.03
HOLE_MIN_INSTANCE_FRACTION = 0.35
OUT_DIR = Path(__file__).parent / "build" / "srvf_averaged"  # overwrite/augment same dir
CANVAS = 220

LOOP_LETTERS = set("абвор фъыь".replace(" ", "")) | set("АБВОРФЪЫЬ")


def extract_outer_and_hole(path: Path):
    """Returns (outer_contour, hole_contour_or_None) in (row, col) coords,
    plus the raw ink mask's shape for reference -- or None if no ink."""
    im = Image.open(path).convert("L")
    arr = np.asarray(im, dtype=np.float32)
    ink = np.clip((BBOX_THRESHOLD - arr) / BBOX_THRESHOLD, 0, None)
    if ink.max() <= 0:
        return None
    mask = ink > INK_FRACTION_THRESHOLD * ink.max()
    if not mask.any():
        return None
    labeled, n_components = ndimage.label(mask, structure=np.ones((3, 3)))
    sizes = ndimage.sum(mask, labeled, range(1, n_components + 1))
    main_mask = labeled == (np.argmax(sizes) + 1)

    contours = measure.find_contours(main_mask.astype(float), level=0.5)
    if not contours:
        return None
    contours_by_area = sorted(contours, key=contour_area, reverse=True)
    outer = contours_by_area[0]
    hole = None
    if len(contours_by_area) > 1:
        second = contours_by_area[1]
        if contour_area(second) >= HOLE_MIN_AREA_FRACTION * contour_area(outer):
            hole = second
    return outer, hole


def contour_centroid_and_scale(contour: np.ndarray) -> tuple[np.ndarray, float]:
    centroid = contour.mean(axis=0)  # (row, col)
    span = contour.max(axis=0) - contour.min(axis=0)
    scale = max(span[0], span[1], 1e-6)
    return centroid, scale


def srvf_mean_norot(curves: list[np.ndarray]) -> np.ndarray | None:
    if len(curves) < MIN_CURVES:
        return None
    beta = np.stack(curves, axis=2)
    crv = fdasrsf.fdacurve(beta, mode="C", N=curves[0].shape[1])
    crv.karcher_mean(rotation=False, parallel=True)
    return crv.beta_mean


def process_group(group: dict, rng: random.Random) -> dict | None:
    members = group["members"]
    if len(members) > MAX_SAMPLES_PER_GROUP:
        members = rng.sample(members, MAX_SAMPLES_PER_GROUP)

    outer_curves, hole_curves = [], []
    rel_offsets, rel_scales = [], []
    for m in members:
        result = extract_outer_and_hole(LETTERS_DIR / m["split"] / m["file"])
        if result is None:
            continue
        outer, hole = result
        outer_r = resample_contour(outer)
        if outer_r is None:
            continue
        outer_curves.append(outer_r)

        if hole is not None:
            hole_r = resample_contour(hole)
            if hole_r is not None:
                hole_curves.append(hole_r)
                outer_c, outer_s = contour_centroid_and_scale(outer)
                hole_c, hole_s = contour_centroid_and_scale(hole)
                rel_offsets.append((hole_c - outer_c) / outer_s)
                rel_scales.append(hole_s / outer_s)

    outer_mean = srvf_mean_norot(outer_curves)
    if outer_mean is None:
        return None

    hole_mean = None
    rel_offset_mean = None
    rel_scale_mean = None
    if len(hole_curves) >= HOLE_MIN_INSTANCE_FRACTION * len(outer_curves):
        hole_mean = srvf_mean_norot(hole_curves)
        if hole_mean is not None:
            rel_offset_mean = np.mean(rel_offsets, axis=0)  # (d_row, d_col)
            rel_scale_mean = float(np.mean(rel_scales))

    return {
        "n_outer": len(outer_curves),
        "n_hole": len(hole_curves),
        "outer_mean": outer_mean,
        "hole_mean": hole_mean,
        "rel_offset": rel_offset_mean,
        "rel_scale": rel_scale_mean,
    }


def fit_hole_polygon(outer_poly: Polygon, outer: np.ndarray, hole_mean: np.ndarray, rel_offset, rel_scale) -> Polygon | None:
    xs, ys = outer[0], outer[1]
    outer_scale = max(xs.max() - xs.min(), ys.max() - ys.min(), 1e-6)
    hxs, hys = hole_mean[0], hole_mean[1]
    h_span = max(hxs.max() - hxs.min(), hys.max() - hys.min(), 1e-6)

    target_cx = xs.mean() + rel_offset[1] * outer_scale  # rel_offset is (row, col) = (y, x)
    target_cy = ys.mean() + rel_offset[0] * outer_scale
    hole_scale_factor = (rel_scale * outer_scale) / h_span

    hcx, hcy = (hxs.min() + hxs.max()) / 2, (hys.min() + hys.max()) / 2
    hx = (hxs - hcx) * hole_scale_factor + target_cx
    hy = (hys - hcy) * hole_scale_factor + target_cy

    hole_poly = Polygon(list(zip(hx, hy)))
    if not hole_poly.is_valid:
        hole_poly = hole_poly.buffer(0)

    cut = outer_poly.difference(hole_poly)
    removed_fraction = 1 - cut.area / max(outer_poly.area, 1e-9)
    if cut.geom_type == "Polygon" and MIN_REMOVED_FRACTION <= removed_fraction <= MAX_REMOVED_FRACTION:
        return cut
    return None


def render(outer: np.ndarray, hole_info: tuple | None, out_path: Path) -> bool:
    """Returns whether a hole was actually cut (vs. falling back to solid)."""
    xs, ys = outer[0], outer[1]
    x_min, y_min = xs.min(), ys.min()
    scale = (CANVAS - 40) / max(xs.max() - x_min, ys.max() - y_min, 1e-6)

    def to_canvas(poly_xy):
        return [((x - x_min) * scale + 20, (y - y_min) * scale + 20) for x, y in poly_xy]

    outer_poly = Polygon(list(zip(xs, ys)))
    if not outer_poly.is_valid:
        outer_poly = outer_poly.buffer(0)

    final_poly = outer_poly
    hole_cut = False
    if hole_info is not None:
        hole_mean, rel_offset, rel_scale = hole_info
        cut = fit_hole_polygon(outer_poly, outer, hole_mean, rel_offset, rel_scale)
        if cut is not None:
            final_poly = cut
            hole_cut = True

    img = Image.new("L", (CANVAS, CANVAS), 255)
    draw = ImageDraw.Draw(img)
    if final_poly.geom_type == "Polygon":
        draw.polygon(to_canvas(final_poly.exterior.coords), outline=0, fill=0)
        for interior in final_poly.interiors:
            draw.polygon(to_canvas(interior.coords), outline=255, fill=255)
    else:  # shouldn't happen for the no-hole path, but stay safe
        draw.polygon(to_canvas(zip(xs, ys)), outline=0, fill=0)

    img.save(out_path)
    return hole_cut


def main() -> None:
    with open(BUCKETS_PATH) as f:
        data = json.load(f)
    groups = data["groups"]
    slots = data["slots"]

    target_group_ids = sorted({s["group_id"] for s in slots if s["char"] in LOOP_LETTERS})
    print(f"{len(target_group_ids)} groups with a loop-letter center char (of {len(groups)} total)")

    rng = random.Random(RANDOM_SEED)
    t_start = time.time()
    n_attempted, n_cut = 0, 0
    for i, group_id in enumerate(target_group_ids):
        group = groups[group_id]
        try:
            result = process_group(group, rng)
        except Exception as e:
            print(f"group {group_id} failed: {e}", flush=True)
            continue
        if result is None:
            continue

        np.save(OUT_DIR / f"{group_id}.npy", result["outer_mean"])
        hole_info = None
        if result["hole_mean"] is not None:
            n_attempted += 1
            np.save(OUT_DIR / f"{group_id}_hole.npy", result["hole_mean"])
            np.save(OUT_DIR / f"{group_id}_hole_meta.npy", np.array([*result["rel_offset"], result["rel_scale"]]))
            hole_info = (result["hole_mean"], result["rel_offset"], result["rel_scale"])
        hole_cut = render(result["outer_mean"], hole_info, OUT_DIR / f"{group_id}_preview.png")
        n_cut += hole_cut

        if i % 100 == 0:
            elapsed = time.time() - t_start
            rate = (i + 1) / max(elapsed, 1e-6)
            eta_min = (len(target_group_ids) - i - 1) / max(rate, 1e-6) / 60
            print(
                f"{i}/{len(target_group_ids)} (n_outer={result['n_outer']}, n_hole={result['n_hole']}, "
                f"hole_cut={hole_cut}) elapsed={elapsed/60:.1f}min eta={eta_min:.1f}min",
                flush=True,
            )

    print(f"done: {n_cut}/{n_attempted} attempted holes passed the sanity gate and were cut "
          f"(of {len(target_group_ids)} loop-letter groups total)")


if __name__ == "__main__":
    main()
