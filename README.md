# Izvod

An original, free/open Russian cursive handwriting font, derived statistically
from a corpus of real Russian handwriting rather than hand-drawn — with
glyph shapes that depend on neighboring letters, the way cursive actually
joins. This README tracks the research findings, working plan, and project
layout.

The name **izvod** (извод) is a term from Slavic textual criticism for a
*recension* — a version of a manuscript tradition synthesized by comparing
many individual witness copies. This font is, in the same sense, an izvod of
Russian cursive: distilled from many real writers' hands rather than drawn
by one.

## Is anyone doing this already?

No prior project combines all three of: (1) corpus-scale averaging across
many real writers, (2) context-dependent/joining glyph variants, and (3) an
open, installable OpenType font — for any script, let alone Cyrillic. Closest
precedents:

- **BIC "Universal Typeface Experiment"** (2014-2016) — averaged 1.7M+
  handwritten capitals from 400k+ contributors, never released as a font, no
  joining logic. Its documented failure mode (naive averaging → bland,
  characterless mean) is the main cautionary lesson for this project: prefer
  context-conditioned clusters over one global average per letter.
- **Anna Zhang, "Mean Hand"** (2026) — pixel-averaged EMNIST samples into a
  real SIL OFL-licensed font. Latin-only, isolated letters, no joining/context.
  Closest actual shipped precedent to build on conceptually.

## Data

Built from existing offline (scanned/photographed) corpora rather than newly
collected data, so dataset license compatibility with an *open* font release
drove the selection:

| Dataset | License | Role |
|---|---|---|
| [school_notebooks_RU](https://huggingface.co/datasets/ai-forever/school_notebooks_RU) | MIT | Primary corpus — downloaded and processed, see below |
| [HWR200](https://huggingface.co/datasets/AntiplagiatCompany/HWR200) | Apache 2.0 | Downloaded; processing deferred, see below |
| [CoMNIST](https://github.com/GregVial/CoMNIST) | CC BY-SA 4.0 | Supplementary — isolated-letter baseline shapes only, no joining context |
| HKR (Handwritten Kazakh/Russian) | CC BY-NC-ND | **Excluded** — NC/ND conflicts with shipping a derivative open font, unless authors grant an exception |
| Digital Peter | — | **Excluded** — single 18th-century writer, not useful for corpus averaging |

`school_notebooks_RU` is children's schoolwork — avoid displaying identifiable
individual samples in any publication; show only averaged/aggregated outputs.

Raw downloaded data is not committed to the repo (see `data/README.md` and the
root `.gitignore`).

**school_notebooks_RU has been downloaded and processed**
(`pipeline/segmentation/extract_words_school_notebooks.py`): its COCO
annotations include word-level polygons + transcriptions directly (the
`pupil_text` category), so extraction was a straightforward crop-and-save,
yielding 294,123 real cursive word images with verified transcriptions
(243,692 train / 25,138 val / 25,293 test; ~11GB, gitignored under
`pipeline/segmentation/build/`).

**HWR200 has been downloaded but processing is deferred.** Its annotations
turned out to be page/document-level only (`sentences`/`full_text` for the
whole photographed document, no line or word bounding boxes) — it's built
for text-reuse/plagiarism-detection research (2,651 of 2,723 texts are
labeled "Reuse"), not word-aligned OCR. Getting usable (image, text) pairs
out of it needs real text-line detection + alignment first, which is closer
to roadmap step 3 (the CTC/HTR segmentation stage) than to simple data prep,
so it's on hold until that stage is actually being built — at which point
HWR200 becomes another source to run through it.

## Layout

- `data/` — dataset download scripts and notes (raw data itself is gitignored)
- `pipeline/` — segmentation/alignment, contextual bucketing, shape averaging, vectorization; `pipeline/mvp/` holds the working non-contextual proof of concept (see below)
- `fea/` — OpenType feature (`calt`) rule generation and font compilation

Python tooling is managed with [`uv`](https://docs.astral.sh/uv/) (`pyproject.toml`/`uv.lock`); run scripts with `uv run <script>`. The one exception is FontForge's scripting API (`pipeline/mvp/build_font.py`), which must run under FontForge's own bundled Python via `fontforge -lang=py -script ...`, since the `fontforge` module is a compiled extension that isn't pip-installable.

## License

Code (everything except the font itself) is licensed under the **GNU GPLv3**
(`LICENSE`). The font — once built — is licensed separately under the **SIL
Open Font License 1.1** (`OFL.txt`), the standard license for open fonts; the
compiled font files should carry/reference `OFL.txt` alongside them per the
OFL's terms.

## Roadmap

1. Scaffold & license groundwork *(done)*
2. MVP: non-contextual average font *(done, see `pipeline/mvp/`)* — CoMNIST
   isolated letters → bounding-box-normalized pixel averaging, thresholded
   (à la Mean Hand) → potrace → FontForge → a plain OTF (`Izvod-MVP.otf`, no
   `calt` rules). This validated the full data → raster → vector → font
   pipeline end to end. First pass treated each letter's folder as one
   undifferentiated pool and produced distorted/unrecognizable shapes for a
   handful of letters (Г, Д, Ж, П, Ф) — root cause turned out to be that
   CoMNIST doesn't separate upper/lowercase: contributors freely mixed
   block-print capitals with looped cursive lowercase in the same folder
   (confirmed by eye, e.g. the "Д" folder mixes rectangular "Д" with looped
   "д"), so naive averaging blended two unrelated shapes. Fixed by splitting
   each letter's samples into two shape clusters via unsupervised k-means
   before averaging (`pipeline/mvp/average_letters.py`), then a human
   (looking at `case_review_*.png`) labels which cluster is upper/lower
   (`pipeline/mvp/case_assignment.py`) — k-means only detects "these differ",
   not which is which. For most letters the two clusters turned out to be
   the *same* shape (contributors mostly wrote print-style regardless of
   case), so both slots reuse the merged average there; a genuine split was
   only found — and used — for Б, Г, Д, Ж, Л, П, Т, Ф, Ц, Ч, Ш, Щ. This
   fixed Г, Д, П cleanly; Ж and Ф's lowercase clusters remain noisy (small,
   high-variance samples, likely genuinely inconsistent cursive forms across
   writers, not a pipeline bug). This kind of failure mode — naive averaging
   blending unrelated shapes — is exactly the BIC Universal Typeface
   Experiment's cautionary lesson, and is the concrete motivation for step
   4's more principled, context-aware shape-averaging method.
3. Segmentation pipeline *(done, see `pipeline/segmentation/htr/`)* — trained
   a from-scratch CRNN (CNN + unidirectional LSTM + CTC) on the
   school_notebooks_RU word crops (~9% character error rate after 15
   epochs), then used [`ctc-segmentation`](https://github.com/lumaku/ctc-segmentation)
   over its output to recover each character's position within its word.
   Result: **1,563,588 character-level, in-context (left/right neighbor)
   glyph crops** from 294,010 words. Two real bugs surfaced and were fixed:
   a bidirectional LSTM (plus, independently, the CNN's own receptive field)
   let the model "see ahead" and front-load a whole short word's recognition
   into its first few frames, misaligning everything after; and
   `ctc-segmentation`'s raw per-character span is a narrow confidence-peak
   location, not a true boundary, so crops are built from the midpoints
   between consecutive characters' peaks instead. Full account in
   `pipeline/README.md`.
4. Contextual shape averaging *(done, see `pipeline/averaging/`)* —
   bucketed the letter crops by (left, letter, right) with trigram → bigram
   → unconditioned back-off (15,830 slots resolved to 9,220 unique groups).
   Tried simple per-bucket pixel averaging first (like the MVP) but even
   after fixing a real bug (stray ink from adjacent notebook lines
   distorting the bounding box), it plateaus around 0.3-0.4 peak ink density
   regardless of bucket size — correct rough topology, not a crisp
   letterform, since real handwriting has more path variance than naive
   pixel-stacking can align. Elastic shape analysis (SRVF, via
   [`fdasrsf`](https://github.com/jdtuck/fdasrsf_python)'s closed-curve
   Karcher mean) on the exact same data produces genuinely clean,
   recognizable strokes — confirmed at full scale (9,215/9,220 groups
   averaged successfully in ~4.7 hours; spot-checked against the identical
   random sample that looked like blobs under raster averaging, now
   uniformly clean). Two further gaps surfaced by directly checking "do
   these actually look like letters" rather than trusting the metrics:
   SRVF discards each glyph's relative scale/baseline (fixed —
   `compute_scale_baseline.py` — validated against known ascender/descender
   behavior), and loop letters (о, а, в, ...) needed real per-bucket hole
   cutting, which only reliably works for 719/2,780 (26%) of loop-letter
   buckets (rest safely fall back to solid; a fully robust fix needs joint
   outer+hole registration, noted as follow-up research).
5. Vectorization: first real test font *(done, see `pipeline/vectorize/`)*
   — `Izvod-Test.otf`, one representative (non-contextual) shape per
   letter, smoothed and correctly scaled/positioned via the fixes above.
   The actual pipeline's shapes, assembled into an installable font and
   rendered, for the first time. Confirms the mechanics work (smooth,
   consistent baseline/sizing) but doesn't read as legible text yet —
   expected, since these are unconnected fragments with no joining
   mechanism, which is exactly what step 6 solves.
6. Font engineering: `calt` contextual substitution *(done, see `fea/` and
   `pipeline/README.md`)* — generates GSUB rules programmatically via
   `fontTools.feaLib` so each letter's glyph is chosen from its actual
   neighbors. A first attempt (one alternate glyph per distinct bucket,
   matched by specific neighboring letter) surfaced and fixed two real
   OpenType correctness bugs (cross-letter lookup interaction; rule-order
   sensitivity around word-boundary `ignore sub` guards), but then hit a
   hard scaling wall: the most common letters had hundreds of alternates
   (о: 616), and each needed its neighbors' *entire* alternate set as
   backtrack/lookahead context, producing a GSUB table too large for
   OpenType's 16-bit offsets even with HarfBuzz's repacker (two full
   compiles failed after ~30 minutes each). Fixed by deriving entry/exit
   *shape-equivalence classes* empirically (k-means on each bucket's
   entry/exit region shape, pooled across all 62 letters) and matching
   context by class rather than specific letter — the approach originally
   planned to avoid a 33×33 rule matrix, which the first attempt had
   skipped. Result: 1,456 rules (down from 7,471), 699 glyphs (down from
   9,166), compiles in under a second, verified via `hb-shape` across ~60
   words/contexts with no crashes or unsubstituted gaps.
7. Evaluation: readability/naturalness review (ideally with native Russian
   speakers), comparison against the BIC/Mean Hand blandness failure mode,
   cross-renderer testing (browsers, LibreOffice, Word, Safari)
8. Release Izvod under SIL OFL (font) / GPLv3 (code); target venues:
   ICDAR/ICFHR, *Pattern Recognition*, or a Slavic-NLP/Digital Humanities
   venue
