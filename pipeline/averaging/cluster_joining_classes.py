#!/usr/bin/env python3
"""Cluster every bucket group's SRVF-averaged shape (build/srvf_averaged)
by how its entry (left) and exit (right) regions look, into a small,
shared set of "joining classes" -- entry classes 0..N_ENTRY_CLASSES-1 and
exit classes 0..N_EXIT_CLASSES-1, pooled across *all* 62 letters.

This is the scalability fix the original roadmap called for and the naive
per-bucket-group `calt` build (pipeline/vectorize/prepare_contextual_glyphs.py,
fea/generate_fea.py) skipped: selecting a letter's contextual glyph by the
*specific* neighboring letter needs up to a 33x33 rule matrix per letter
and, worse, needs each letter's full set of contextual alternates (up to
616 for the most common letters) as the backtrack/lookahead class so
context-matching survives a neighbor already having been substituted by
an earlier-applied lookup -- the resulting GSUB table is too large for
OpenType's 16-bit offsets even with HarfBuzz's repacker (confirmed: two
full-alphabet compiles both failed after ~30 minutes each). Real joining
scripts (Arabic init/medi/fina, Western joining fonts like Bickham Script
Pro) instead select by a small, shared vocabulary of *connection shapes*.
Deriving that vocabulary empirically (rather than hand-designing it) is
exactly what this script does.

A letter's own (entry_class, exit_class) pair, computed directly from its
shape, serves double duty downstream (see prepare_contextual_glyphs.py):
it's both which of that letter's own variants to keep, and -- since any
glyph belongs to exactly one exit_class/entry_class regardless of which
letter it came from -- what a *different* letter's rule should check for
when this glyph is its neighbor. That second use is also what fixes the
sequential-lookup-visibility problem for free: if a neighbor has already
been substituted to one of its own alternates by an earlier lookup, that
alternate's *own* class membership (not the original letter's identity)
is exactly what should be checked -- there's no need for a per-letter
"class of all its variants" proxy at all once matching is by shape class.

Usage: uv run pipeline/averaging/cluster_joining_classes.py
"""
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

BUCKETS_PATH = Path(__file__).parent / "build" / "buckets.json"
AVG_DIR = Path(__file__).parent / "build" / "srvf_averaged"
OUT_PATH = Path(__file__).parent / "build" / "joining_classes.json"

N_ENTRY_CLASSES = 6
N_EXIT_CLASSES = 6
REGION_FRACTION = 0.25  # leftmost/rightmost slice of the bounding box treated as the entry/exit region
MIN_GROUP_MEMBERS = 30  # only fit k-means on groups with enough raw instances that their SRVF mean isn't noise
RANDOM_SEED = 0


def region_descriptor(outer: np.ndarray, side: str) -> np.ndarray | None:
    xs, ys = outer[0], outer[1]
    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()
    width = max(x_max - x_min, 1e-6)
    height = max(y_max - y_min, 1e-6)
    mask = xs <= x_min + REGION_FRACTION * width if side == "entry" else xs >= x_max - REGION_FRACTION * width
    if not mask.any():
        return None
    region_y = (ys[mask] - y_min) / height
    region_x = (xs[mask] - x_min) / width if side == "entry" else (x_max - xs[mask]) / width
    return np.array([region_y.min(), region_y.max(), region_y.mean(), region_x.mean()])


def main() -> None:
    with open(BUCKETS_PATH) as f:
        groups = json.load(f)["groups"]
    print(f"{len(groups)} groups total")

    group_ids, entry_feats, exit_feats, n_members = [], [], [], []
    for group_id, group in enumerate(groups):
        npy_path = AVG_DIR / f"{group_id}.npy"
        if not npy_path.exists():
            continue
        outer = np.load(npy_path)
        entry = region_descriptor(outer, "entry")
        exit_ = region_descriptor(outer, "exit")
        if entry is None or exit_ is None:
            continue
        group_ids.append(group_id)
        entry_feats.append(entry)
        exit_feats.append(exit_)
        n_members.append(len(group["members"]))

    entry_feats = np.stack(entry_feats)
    exit_feats = np.stack(exit_feats)
    n_members = np.array(n_members)
    print(f"{len(group_ids)} groups with valid entry/exit descriptors")

    # A group's SRVF mean is only as reliable as how many raw instances fed
    # it; low-member groups produce noisy, sometimes near-degenerate mean
    # shapes (confirmed visually -- rendering several "п" groups side by
    # side showed clean, consistent arch shapes for high-instance groups
    # but erratic ones for low-instance groups). Fitting k-means on that
    # noise would waste cluster capacity on artifacts rather than genuine
    # entry/exit shape variation, so the cluster *centers* are fit only on
    # well-supported groups; every group (including noisy ones) is then
    # assigned to its nearest fitted center.
    confident = n_members >= MIN_GROUP_MEMBERS
    print(f"{confident.sum()}/{len(group_ids)} groups have >= {MIN_GROUP_MEMBERS} members, used to fit cluster centers")

    entry_scaler = StandardScaler().fit(entry_feats[confident])
    exit_scaler = StandardScaler().fit(exit_feats[confident])
    entry_scaled_fit = entry_scaler.transform(entry_feats[confident])
    exit_scaled_fit = exit_scaler.transform(exit_feats[confident])

    entry_km = KMeans(n_clusters=N_ENTRY_CLASSES, random_state=RANDOM_SEED, n_init=10).fit(entry_scaled_fit)
    exit_km = KMeans(n_clusters=N_EXIT_CLASSES, random_state=RANDOM_SEED, n_init=10).fit(exit_scaled_fit)

    entry_labels = entry_km.predict(entry_scaler.transform(entry_feats))
    exit_labels = exit_km.predict(exit_scaler.transform(exit_feats))

    print("entry class sizes (all groups):", np.bincount(entry_labels).tolist())
    print("exit class sizes (all groups):", np.bincount(exit_labels).tolist())

    results = {}
    for i, group_id in enumerate(group_ids):
        results[str(group_id)] = {
            "entry_class": int(entry_labels[i]),
            "exit_class": int(exit_labels[i]),
        }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(results, f)
    print(f"wrote entry/exit classes for {len(results)} groups to {OUT_PATH}")


if __name__ == "__main__":
    main()
