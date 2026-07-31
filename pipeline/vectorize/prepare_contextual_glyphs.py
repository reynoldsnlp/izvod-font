#!/usr/bin/env python3
"""Prepare contextual glyph variants for the letters in TARGET_LETTERS,
selected by *joining class* rather than specific neighboring letter.

An earlier version of this script gave every distinct (left, char, right)
bucket its own alternate glyph (up to 616 for the most common letters) and
`fea/generate_fea.py` matched a letter's context by that specific
neighboring letter's identity. That produced a GSUB table too large for
OpenType's 16-bit offsets to address at all -- confirmed empirically: two
full-alphabet compiles both failed after ~30 minutes, even with
HarfBuzz's repacker (the standard fix for oversized tables). See
pipeline/README.md for the full account.

This version implements the scaling approach the original project plan
called for and the naive version skipped: pipeline/averaging/
cluster_joining_classes.py clusters every bucket group's shape by how its
entry (left) and exit (right) regions look, into a small, shared set of
"joining classes" (entry classes 0..N_ENTRY-1, exit classes
0..N_EXIT-1) pooled across all 62 letters -- the same move real joining
scripts make (Arabic init/medi/fina, Western cursive fonts like Bickham
Script Pro): a small, shared vocabulary of connection shapes, not one
bespoke rule/glyph per letter pair.

Two distinct uses of a group's own (entry_class, exit_class):
1. It picks which of *this* letter's own variants a given context needs
   (contexts whose bucket groups share a class are merged -- see
   `variant_key` below), directly capping each letter's alternate count at
   (N_ENTRY x N_EXIT) instead of hundreds.
2. It's *also* what a *different* letter's rule should check for when
   this glyph is its neighbor -- any glyph's class membership is a
   property of its own shape, independent of which letter it came from or
   which of that letter's alternates it is. That second use is also what
   fixes the sequential-lookup-visibility problem (a neighbor already
   substituted to one of its own alternates by an earlier-applied lookup)
   for free: the alternate's *own* class is exactly what should be
   checked, so there's no need for the old "class of all of this letter's
   variants" proxy at all.

Since we don't have a specific neighboring *instance*'s shape at
bucketing time (only aggregate trigram/bigram counts), a rule's condition
is keyed by the neighboring *letter's default/most-common class*
(`default_class_by_letter` below) -- a reasonable stand-in for "how this
letter usually joins" without requiring the much larger re-engineering of
re-bucketing from raw instance images by neighbor shape class directly.

Usage: uv run pipeline/vectorize/prepare_contextual_glyphs.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.interpolate import splev, splprep
from shapely.geometry import Polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "averaging"))
from srvf_average_holes import MAX_REMOVED_FRACTION, MIN_REMOVED_FRACTION  # noqa: E402

BUCKETS_PATH = Path(__file__).resolve().parents[1] / "averaging" / "build" / "buckets.json"
SCALE_BASELINE_PATH = Path(__file__).resolve().parents[1] / "averaging" / "build" / "scale_baseline.json"
JOINING_CLASSES_PATH = Path(__file__).resolve().parents[1] / "averaging" / "build" / "joining_classes.json"
AVG_DIR = Path(__file__).resolve().parents[1] / "averaging" / "build" / "srvf_averaged"
OUT_PATH = Path(__file__).parent / "build" / "contextual_glyphs.json"

RESAMPLE_POINTS = 150
REFERENCE_HEIGHT = 700.0
LEFT_BEARING = 40.0

RUSSIAN_UPPER = list("АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ")
ALL_LETTERS = [c for letter in RUSSIAN_UPPER for c in (letter, letter.lower())]
TARGET_LETTERS = ALL_LETTERS


def smooth_and_resample(xs: np.ndarray, ys: np.ndarray, n: int = RESAMPLE_POINTS) -> np.ndarray:
    tck, _ = splprep([xs, ys], s=0, per=1, k=3)
    u_new = np.linspace(0, 1, n, endpoint=False)
    xs_smooth, ys_smooth = splev(u_new, tck)
    return np.stack([xs_smooth, ys_smooth])


def try_cut_hole(outer_smooth, hole_smooth, rel_offset, rel_scale) -> Polygon | None:
    xs, ys = outer_smooth[0], outer_smooth[1]
    outer_scale = max(xs.max() - xs.min(), ys.max() - ys.min(), 1e-6)
    outer_poly = Polygon(list(zip(xs, ys)))
    if not outer_poly.is_valid:
        outer_poly = outer_poly.buffer(0)

    hxs, hys = hole_smooth[0], hole_smooth[1]
    h_span = max(hxs.max() - hxs.min(), hys.max() - hys.min(), 1e-6)
    target_cx = xs.mean() + rel_offset[1] * outer_scale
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


def fit_transform(y_min, y_max, x_min, rel_top, rel_bottom, baseline_frac) -> dict:
    font_top_y = (baseline_frac - rel_top) * REFERENCE_HEIGHT
    font_bottom_y = (baseline_frac - rel_bottom) * REFERENCE_HEIGHT
    scale = (font_top_y - font_bottom_y) / max(y_max - y_min, 1e-9)
    return {"x_min": x_min, "y_min": y_min, "font_top_y": font_top_y, "scale": scale}


def apply_transform(xs, ys, t) -> list[list[float]]:
    font_x = (xs - t["x_min"]) * t["scale"] + LEFT_BEARING
    font_y = t["font_top_y"] - (ys - t["y_min"]) * t["scale"]
    return [[float(x), float(y)] for x, y in zip(font_x, font_y)]


def build_glyph_from_group(group_id: int, stats: dict, baseline_frac: float) -> dict | None:
    outer_path = AVG_DIR / f"{group_id}.npy"
    if not outer_path.exists():
        return None
    outer_raw = np.load(outer_path)
    outer_smooth = smooth_and_resample(outer_raw[0], outer_raw[1])

    interior_xy = None
    hole_path = AVG_DIR / f"{group_id}_hole.npy"
    hole_meta_path = AVG_DIR / f"{group_id}_hole_meta.npy"
    if hole_path.exists() and hole_meta_path.exists():
        hole_raw = np.load(hole_path)
        hole_smooth = smooth_and_resample(hole_raw[0], hole_raw[1])
        meta = np.load(hole_meta_path)
        cut_poly = try_cut_hole(outer_smooth, hole_smooth, meta[:2], meta[2])
        if cut_poly is not None:
            exterior_xy = np.array(cut_poly.exterior.coords[:-1]).T
            if cut_poly.interiors:
                interior_xy = np.array(cut_poly.interiors[0].coords[:-1]).T
        else:
            exterior_xy = outer_smooth
    else:
        exterior_xy = outer_smooth

    t = fit_transform(exterior_xy[1].min(), exterior_xy[1].max(), exterior_xy[0].min(),
                       stats["rel_top"], stats["rel_bottom"], baseline_frac)
    entry = {
        "advance_width": stats["rel_width"] * REFERENCE_HEIGHT + LEFT_BEARING * 2,
        "outer": apply_transform(exterior_xy[0], exterior_xy[1], t),
    }
    if interior_xy is not None:
        entry["hole"] = apply_transform(interior_xy[0], interior_xy[1], t)
    return entry


def main() -> None:
    with open(BUCKETS_PATH) as f:
        data = json.load(f)
    slots = data["slots"]
    with open(SCALE_BASELINE_PATH) as f:
        scale_baseline = json.load(f)
    with open(JOINING_CLASSES_PATH) as f:
        joining_classes = json.load(f)

    def usable(s):
        gid = str(s["group_id"])
        return gid in scale_baseline and gid in joining_classes and (AVG_DIR / f"{s['group_id']}.npy").exists()

    # Estimate baseline the same way as prepare_test_font_glyphs.py: median
    # rel_bottom of each target letter's single best (default) slot.
    default_slot_by_letter = {}
    for letter in TARGET_LETTERS:
        candidates = [s for s in slots if s["char"] == letter and s["source_level"] == "trigram" and usable(s)]
        if not candidates:
            candidates = [s for s in slots if s["char"] == letter and usable(s)]
        if candidates:
            default_slot_by_letter[letter] = max(candidates, key=lambda s: s["n_trigram_instances"])
    baseline_frac = float(np.median([scale_baseline[str(s["group_id"])]["rel_bottom"] for s in default_slot_by_letter.values()]))
    print(f"baseline_frac = {baseline_frac:.3f}")

    # A letter's "default class" stands in for "how this letter usually
    # joins" when it's the *neighbor* in another letter's rule condition --
    # we don't have a specific neighboring instance's own shape at
    # bucketing time, only aggregate counts, so its most common variant's
    # class is the best available estimate.
    default_class_by_letter = {}
    for letter, slot in default_slot_by_letter.items():
        default_class_by_letter[letter] = joining_classes[str(slot["group_id"])]

    glyphs = {}  # glyph_name -> outline entry
    glyph_classes = {}  # glyph_name -> {"entry_class":, "exit_class":}
    letter_rules = {}  # letter -> {"default": glyph_name, "rules": [{"left_class":, "right_class":, "glyph":, "n":}]}

    for letter, default_slot in default_slot_by_letter.items():
        default_group_id = default_slot["group_id"]
        default_variant_key = (
            joining_classes[str(default_group_id)]["entry_class"],
            joining_classes[str(default_group_id)]["exit_class"],
        )

        letter_slots = [s for s in slots if s["char"] == letter and s["source_level"] != "unigram" and usable(s)]

        # variant_key = (this letter's own entry_class, exit_class) for the
        # group a slot resolved to -- caps this letter's alternate count at
        # N_ENTRY x N_EXIT (in practice far fewer, since not every class
        # combination occurs) instead of one alternate per distinct bucket.
        variant_support = defaultdict(float)  # variant_key -> total instance weight, to pick the best representative group
        variant_best_group = {}  # variant_key -> group_id with the most instance weight seen so far
        rule_support = defaultdict(lambda: defaultdict(float))  # rule_key -> variant_key -> total weight

        for s in letter_slots:
            gid = s["group_id"]
            variant_key = (joining_classes[str(gid)]["entry_class"], joining_classes[str(gid)]["exit_class"])
            n = s["n_trigram_instances"]
            if n > variant_support[variant_key]:
                variant_support[variant_key] = n
                variant_best_group[variant_key] = gid
            # variant_support tracks the single best-supported *group*, not
            # a sum, so it doesn't just re-pick whichever group happens to
            # be pointed to by the most slots via back-off.

            level = s["source_level"]
            if level in ("trigram", "bigram_left"):
                left_class = "BOUNDARY" if s["left"] is None else default_class_by_letter.get(s["left"], {}).get("exit_class")
            else:
                left_class = "UNCONSTRAINED"
            if level in ("trigram", "bigram_right"):
                right_class = "BOUNDARY" if s["right"] is None else default_class_by_letter.get(s["right"], {}).get("entry_class")
            else:
                right_class = "UNCONSTRAINED"
            if left_class is None or right_class is None:
                continue  # neighbor letter out of scope (no default class, e.g. missing letter or punctuation)

            rule_support[(left_class, right_class)][variant_key] += n

        # Resolve each rule's winning variant (by total supporting weight),
        # then build only the glyphs actually used as either the default or
        # a rule's winner.
        used_variant_keys = {default_variant_key}
        rule_winner = {}
        for rule_key, by_variant in rule_support.items():
            winner = max(by_variant, key=by_variant.get)
            rule_winner[rule_key] = winner
            used_variant_keys.add(winner)

        variant_glyph_name = {}
        default_glyph_name = None
        for variant_key in used_variant_keys:
            gid = variant_best_group.get(variant_key, default_group_id)
            entry_class, exit_class = variant_key
            glyph_name = letter if variant_key == default_variant_key else f"{letter}.e{entry_class}x{exit_class}"
            variant_glyph_name[variant_key] = glyph_name
            glyphs[glyph_name] = build_glyph_from_group(gid, scale_baseline[str(gid)], baseline_frac)
            glyph_classes[glyph_name] = {"entry_class": entry_class, "exit_class": exit_class}
            if variant_key == default_variant_key:
                default_glyph_name = glyph_name

        rules = []
        for rule_key, variant_key in rule_winner.items():
            if variant_key == default_variant_key:
                continue  # resolves to the default glyph; a rule would be a no-op
            rules.append({
                "left_class": rule_key[0],
                "right_class": rule_key[1],
                "glyph": variant_glyph_name[variant_key],
                "n": rule_support[rule_key][variant_key],
            })

        # Order so a chain-context lookup (see generate_fea.py) never lets a
        # later, less-specific rule get shadowed by an earlier one, and
        # never lets a "boundary" (start/end-of-word) rule's necessarily
        # broad `ignore sub ... @AllLetters ...` guard steal a case a
        # later, more specific rule should have handled -- both failure
        # modes were found empirically via hb-shape when this scoring used
        # specific neighboring *letters* instead of classes; the same
        # ranking argument applies unchanged to classes. HarfBuzz tries a
        # lookup's rules in written order and stops at the first match --
        # substitution *or* a no-op `ignore` -- so rule order is a real
        # correctness constraint, not just style.
        #
        # Per side, rank a rule's constraint: a specific class (2) is
        # strongest, a boundary/"nothing there" constraint (1) is next --
        # it still narrows the match, but can only be tested via a broad
        # `ignore` that also fires for *any* real letter -- and "not
        # constrained at all" (0, bigram levels don't check the far side)
        # is weakest. Sort by summed rank descending (more total constraint
        # first), and among ties, prefer fewer boundary sides (0 beats 2):
        # a rule using no boundary ignores at all can never incorrectly
        # shadow anything, so it must never be delayed behind one that
        # does.
        def side_rank(value):
            if value == "UNCONSTRAINED":
                return 0
            if value == "BOUNDARY":
                return 1
            return 2

        def score(r):
            left_rank = side_rank(r["left_class"])
            right_rank = side_rank(r["right_class"])
            boundary_count = int(left_rank == 1) + int(right_rank == 1)
            return (-(left_rank + right_rank), boundary_count)

        rules.sort(key=score)

        letter_rules[letter] = {"default": default_glyph_name, "rules": rules}
        print(f"{letter!r}: default={default_glyph_name} ({default_slot['n_trigram_instances']} n), "
              f"{len(used_variant_keys) - 1} alternates, {len(rules)} rules")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(
            {
                "baseline_frac": baseline_frac,
                "reference_height": REFERENCE_HEIGHT,
                "glyphs": glyphs,
                "glyph_classes": glyph_classes,
                "letters": letter_rules,
            },
            f,
            ensure_ascii=False,
        )
    print(f"wrote {len(glyphs)} glyphs, {len(letter_rules)} letters to {OUT_PATH}")


if __name__ == "__main__":
    main()
