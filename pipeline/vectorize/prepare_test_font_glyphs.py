#!/usr/bin/env python3
"""Prepare glyph outline data for a first, non-contextual test font built
from the real SRVF-averaged shapes (as opposed to the mvp/ pipeline's
CoMNIST-based proof of concept). For each of the 66 upper/lower Russian
letter forms, picks the single highest-instance-count trigram bucket as a
representative "default" shape (no `calt` contextual substitution yet --
that's the next stage, once this first real-data test font is visually
validated).

Three things this does that the raw SRVF output doesn't give you on its own:

1. Smoothing: the SRVF mean contours are only 30-point polygons
   (coarse/faceted for a smooth letter curve like "о") -- fits a periodic
   cubic smoothing spline through each (exact interpolation, s=0, just a
   smoother curve *between* the existing points) and resamples densely
   (150 points).
2. Sizing/positioning via pipeline/averaging/build/scale_baseline.json --
   the fix for the scale/baseline gap found earlier: SRVF discards each
   glyph's original relative height and vertical position, so assembling
   glyphs naively (each independently normalized) doesn't produce a
   consistent baseline or relative sizing across letters. Each glyph's
   contour is affine-mapped (uniform scale, preserving aspect ratio, plus
   a vertical flip since image row-down becomes font Y-up) so its
   top/bottom land at the font-unit positions implied by its
   rel_top/rel_bottom, relative to an empirically estimated baseline (the
   median rel_bottom across all selected glyphs, since most letters have
   no descender and should sit on the same baseline).
3. Re-deriving whether each candidate hole actually passed
   srvf_average_holes.py's sanity gate -- that script saved a
   `{group_id}_hole.npy` file whenever a hole was *attempted* (enough
   instances had one), not only when the geometric fit was well-formed;
   the well-formed/fallback-to-solid decision itself was only ever
   recorded as a rendered PNG, not machine-readably. Recomputes the same
   fit + gate here (on the smoothed contours) to decide, per glyph,
   whether to actually cut a hole.

FontForge's own bundled Python doesn't have scipy or shapely, so the
already-smoothed, already-positioned, already-decided point data is
exported (JSON) for the FontForge-side build script to consume directly
via moveTo/lineTo -- see build_test_font.py.

Usage: uv run pipeline/vectorize/prepare_test_font_glyphs.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import splev, splprep
from shapely.geometry import Polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "averaging"))
from srvf_average_holes import MAX_REMOVED_FRACTION, MIN_REMOVED_FRACTION  # noqa: E402

BUCKETS_PATH = Path(__file__).resolve().parents[1] / "averaging" / "build" / "buckets.json"
SCALE_BASELINE_PATH = Path(__file__).resolve().parents[1] / "averaging" / "build" / "scale_baseline.json"
AVG_DIR = Path(__file__).resolve().parents[1] / "averaging" / "build" / "srvf_averaged"
OUT_PATH = Path(__file__).parent / "build" / "test_font_glyphs.json"

RUSSIAN_UPPER = list("АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ")
RESAMPLE_POINTS = 150
REFERENCE_HEIGHT = 700.0  # font units spanned by a "full word crop height" (rel 0..1)
LEFT_BEARING = 40.0


def smooth_and_resample(xs: np.ndarray, ys: np.ndarray, n: int = RESAMPLE_POINTS) -> np.ndarray:
    tck, _ = splprep([xs, ys], s=0, per=1, k=3)
    u_new = np.linspace(0, 1, n, endpoint=False)
    xs_smooth, ys_smooth = splev(u_new, tck)
    return np.stack([xs_smooth, ys_smooth])


def pick_default_group(slots: list[dict], char: str) -> dict | None:
    candidates = [s for s in slots if s["char"] == char and s["source_level"] == "trigram"]
    if not candidates:
        candidates = [s for s in slots if s["char"] == char]
    if not candidates:
        return None
    return max(candidates, key=lambda s: s["n_trigram_instances"])


def try_cut_hole(outer_smooth: np.ndarray, hole_smooth: np.ndarray, rel_offset, rel_scale) -> Polygon | None:
    """Mirrors srvf_average_holes.fit_hole_polygon's positioning + sanity
    gate, applied to the (already smoothed/densified) contours."""
    xs, ys = outer_smooth[0], outer_smooth[1]
    outer_scale = max(xs.max() - xs.min(), ys.max() - ys.min(), 1e-6)
    outer_poly = Polygon(list(zip(xs, ys)))
    if not outer_poly.is_valid:
        outer_poly = outer_poly.buffer(0)

    hxs, hys = hole_smooth[0], hole_smooth[1]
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


def fit_transform(y_min: float, y_max: float, x_min: float, rel_top: float, rel_bottom: float, baseline_frac: float) -> dict:
    font_top_y = (baseline_frac - rel_top) * REFERENCE_HEIGHT
    font_bottom_y = (baseline_frac - rel_bottom) * REFERENCE_HEIGHT
    scale = (font_top_y - font_bottom_y) / max(y_max - y_min, 1e-9)
    return {"x_min": x_min, "y_min": y_min, "font_top_y": font_top_y, "scale": scale}


def apply_transform(xs: np.ndarray, ys: np.ndarray, t: dict) -> list[list[float]]:
    font_x = (xs - t["x_min"]) * t["scale"] + LEFT_BEARING
    font_y = t["font_top_y"] - (ys - t["y_min"]) * t["scale"]
    return [[float(x), float(y)] for x, y in zip(font_x, font_y)]


def main() -> None:
    with open(BUCKETS_PATH) as f:
        data = json.load(f)
    slots = data["slots"]
    with open(SCALE_BASELINE_PATH) as f:
        scale_baseline = json.load(f)

    selections = {}
    for letter in RUSSIAN_UPPER:
        for case_letter in (letter, letter.lower()):
            slot = pick_default_group(slots, case_letter)
            if slot is None:
                print(f"no bucket found for {case_letter!r}, skipping")
                continue
            group_id = slot["group_id"]
            if str(group_id) not in scale_baseline or not (AVG_DIR / f"{group_id}.npy").exists():
                print(f"{case_letter!r}: group {group_id} missing shape/scale data, skipping")
                continue
            selections[case_letter] = slot

    all_rel_bottom = [scale_baseline[str(s["group_id"])]["rel_bottom"] for s in selections.values()]
    baseline_frac = float(np.median(all_rel_bottom))
    print(f"estimated baseline_frac (median rel_bottom) = {baseline_frac:.3f}")

    glyphs = {}
    n_holes_cut = 0
    for case_letter, slot in selections.items():
        group_id = slot["group_id"]
        stats = scale_baseline[str(group_id)]
        outer_raw = np.load(AVG_DIR / f"{group_id}.npy")
        outer_smooth = smooth_and_resample(outer_raw[0], outer_raw[1])

        hole_path = AVG_DIR / f"{group_id}_hole.npy"
        hole_meta_path = AVG_DIR / f"{group_id}_hole_meta.npy"
        cut_poly = None
        if hole_path.exists() and hole_meta_path.exists():
            hole_raw = np.load(hole_path)
            hole_smooth = smooth_and_resample(hole_raw[0], hole_raw[1])
            meta = np.load(hole_meta_path)
            rel_offset, rel_scale = meta[:2], meta[2]
            cut_poly = try_cut_hole(outer_smooth, hole_smooth, rel_offset, rel_scale)

        interior_xy = None
        if cut_poly is not None:
            # The difference can also come back as a single ring with a
            # notch cut into its *exterior* boundary (the hole polygon
            # touching/crossing the outer boundary), not a true interior
            # ring -- still a valid, well-formed, improved-over-solid
            # shape, just nothing separate to cut out as a "hole" per se.
            exterior_xy = np.array(cut_poly.exterior.coords[:-1]).T
            if cut_poly.interiors:
                n_holes_cut += 1
                interior_xy = np.array(cut_poly.interiors[0].coords[:-1]).T
        else:
            exterior_xy = outer_smooth

        t = fit_transform(exterior_xy[1].min(), exterior_xy[1].max(), exterior_xy[0].min(),
                           stats["rel_top"], stats["rel_bottom"], baseline_frac)

        entry = {
            "group_id": group_id,
            "context": [slot["left"], slot["char"], slot["right"]],
            "n_instances": slot["n_trigram_instances"],
            "advance_width": stats["rel_width"] * REFERENCE_HEIGHT + LEFT_BEARING * 2,
            "outer": apply_transform(exterior_xy[0], exterior_xy[1], t),
        }
        if interior_xy is not None:
            entry["hole"] = apply_transform(interior_xy[0], interior_xy[1], t)

        glyphs[case_letter] = entry
        print(
            f"{case_letter!r}: group {group_id} ({slot['left']}, {slot['char']}, {slot['right']}), "
            f"n={slot['n_trigram_instances']}, hole={'yes' if interior_xy is not None else 'no'}"
        )

    print(f"{n_holes_cut} glyphs got a real hole cut (of {len(glyphs)} total)")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump({"baseline_frac": baseline_frac, "reference_height": REFERENCE_HEIGHT, "glyphs": glyphs}, f, ensure_ascii=False)
    print(f"wrote {len(glyphs)} glyphs to {OUT_PATH}")


if __name__ == "__main__":
    main()
