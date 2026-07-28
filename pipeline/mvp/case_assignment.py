"""Which k-means cluster (from average_letters.py) is uppercase vs lowercase
for each letter -- determined by a human looking at
pipeline/mvp/build/case_review_*.png, since clustering only tells us two
groups of samples look different, not which one is which.

For most letters, the two clusters turned out to be the *same* letterform
(k-means splitting on stroke-width/style noise, not case) -- CoMNIST
contributors mostly wrote a print-style capital regardless of which case was
intended. In those cases CASE_SPLIT maps to None, and both the uppercase and
lowercase glyph slots are filled from the merged, unsplit average (more
samples => smoother average) instead of an arbitrary cluster. This is an
honest simplification: those "lowercase" glyphs are really just the same
print-capital shape, not true handwritten lowercase forms -- flagged here
rather than left implicit.

Where a real shape split was visible, the value is (upper_cluster_index,
lower_cluster_index). A few of these "lowercase" clusters are themselves
noisy/low-confidence (few clean examples, high within-cluster variance) --
noted per entry.
"""

# letter -> (upper_cluster, lower_cluster) | None
CASE_SPLIT: dict[str, tuple[int, int] | None] = {
    "А": None,
    "Б": (0, 1),  # c1: hooked/looped top, plausible cursive б
    "В": None,
    "Г": (1, 0),  # c0 lower is thin/noisy but is the distinct non-block shape
    "Д": (1, 0),  # clearest split: c0 is a clean looped cursive д
    "Е": None,
    "Ё": None,
    "Ж": (1, 0),  # c0 lower is mostly noise, low confidence
    "З": None,
    "И": None,
    "Й": None,
    "К": None,
    "Л": (1, 0),  # c0 lower has a distinct hook/flourish
    "М": None,
    "Н": None,
    "О": None,
    "П": (0, 1),  # c1 lower is noisy/looped, low confidence
    "Р": None,
    "С": None,
    "Т": (1, 0),  # c0 lower resembles a cursive/"m"-like variant
    "У": None,
    "Ф": (1, 0),  # c0 lower is noisy, low confidence
    "Х": None,
    "Ц": (1, 0),  # c0 lower is noisy, low confidence
    "Ч": (1, 0),  # clear split: c0 lower looks like a distinct cursive ч
    "Ш": (0, 1),  # c1 lower is a rounder/wavier variant
    "Щ": (0, 1),  # c1 lower is a rounder/wavier variant
    "Ъ": None,
    "Ы": None,
    "Ь": None,
    "Э": None,
    "Ю": None,
    "Я": None,
}
