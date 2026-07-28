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
- `fea/` — OpenType feature (`calt`) rule generation and font compilation (not yet implemented)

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
4. Contextual shape averaging: bucket by (left, letter, right) with
   trigram → bigram → unconditioned back-off for sparse contexts; average via
   elastic shape analysis (SRVF, [`fdasrsf`](https://github.com/jdtuck/fdasrsf_python))
5. Font engineering: derive entry/exit-stroke equivalence classes from the
   data (avoids a full 33×33 letter-pair rule matrix), generate `calt`
   contextual-substitution rules programmatically via `fontTools.feaLib`,
   verify with `hb-shape` regression tests
6. Evaluation: readability/naturalness review (ideally with native Russian
   speakers), comparison against the BIC/Mean Hand blandness failure mode,
   cross-renderer testing (browsers, LibreOffice, Word, Safari)
7. Release Izvod under SIL OFL (font) / GPLv3 (code); target venues:
   ICDAR/ICFHR, *Pattern Recognition*, or a Slavic-NLP/Digital Humanities
   venue
