# Pipeline

## `mvp/` — working non-contextual proof of concept

Validates the full data → raster → vector → font path on CoMNIST's isolated
letters, with no contextual/`calt` logic. CoMNIST doesn't label upper vs
lowercase per image (contributors mixed both freely within one folder per
letter), so each letter's samples are first split into two shape clusters
via unsupervised k-means, and a human labels which cluster (if either) is
genuinely upper/lowercase by looking at the review grid — see
`case_assignment.py` for the resulting per-letter table and notes on
confidence. Run in order:

```sh
uv run pipeline/mvp/average_letters.py     # k-means split by shape, then pixel-average + threshold each cluster (+ a merged/unsplit average) -> PBM + preview PNG
uv run pipeline/mvp/render_case_review.py  # both clusters per letter, side by side, for deciding case_assignment.py by eye
uv run pipeline/mvp/vectorize.py           # potrace: PBM (picked per case_assignment.py) -> SVG outline, per case
fontforge -lang=py -script pipeline/mvp/build_font.py   # SVG -> Izvod-MVP.otf, upper+lower codepoints (needs FontForge's own Python)
uv run pipeline/mvp/render_sample.py       # sample sentences (upper & lower), for eyeballing
uv run pipeline/mvp/render_grid.py         # every letter's upper+lower pair labeled, for per-glyph QA
```

Outputs land in `pipeline/mvp/build/` (gitignored — regenerate rather than
commit). Known results: most letters' upper/lower clusters turn out to be
the same shape (contributors mostly wrote print-style regardless of case),
so both slots reuse one merged average there; a real split was found for
Б, Г, Д, Ж, Л, П, Т, Ф, Ц, Ч, Ш, Щ, fixing the earlier broken averages for
Г/Д/П; a few of those lowercase clusters (Ж, Ф in particular) remain noisy.
See the root `README.md` roadmap, step 2, for the full account, and how the
real pipeline below eventually supersedes this whole approach.

## `segmentation/` — real-corpus data prep and character-level alignment

`extract_words_school_notebooks.py` parses `school_notebooks_RU`'s COCO
annotations (`pupil_text` category) and crops each annotated word directly
from its source page image, producing (word image, transcription) pairs —
294,123 of them (`pipeline/segmentation/build/school_notebooks/`,
gitignored; ~11GB). This is genuine joined cursive handwriting, unlike the
MVP's isolated CoMNIST letters.

`HWR200` was downloaded (`data/raw/hwr200/`) but is **not yet processed**:
its annotations are page/document-level only (full-text transcriptions of
whole photographed documents, no line or word boxes — it's built for
text-reuse/plagiarism-detection research, not word-aligned OCR), so it needs
real text-line detection + alignment before it yields anything usable here.
That's folded into a future pass over the segmentation stage rather than
handled separately.

### `htr/` — CTC recognizer + forced alignment (done)

Word-level (image, text) pairs are exactly the supervision a CTC-trained
recognizer needs (no character alignment required to *train* it), so
`train.py` fits a from-scratch CRNN (`model.py`: CNN + unidirectional LSTM +
CTC, `vocab.py`/`dataset.py` for the 148-character vocabulary and
batching) on the school_notebooks_RU word crops, converging to ~9% character
error rate in 15 epochs (`build/htr/best.pt`). `align.py` then runs
[`ctc-segmentation`](https://github.com/lumaku/ctc-segmentation) over the
trained model's per-frame output to recover each character's position
within its word, and `extract_letters.py` uses that to crop character-level,
in-context (left/right neighbor) glyph images — **1,563,588** of them
(`build/letters/`, gitignored; ~7.6GB), from 294,010 of 294,123 words
(113 skipped: words too long relative to the model's output length).

Run in order:
```sh
uv run pipeline/segmentation/htr/vocab.py                              # build character vocabulary
uv run pipeline/segmentation/htr/train.py --epochs 15                  # train the CRNN+CTC recognizer
uv run pipeline/segmentation/htr/extract_letters.py --checkpoint best.pt  # align + crop context-labeled letters
```

Two real bugs surfaced and were fixed along the way (see docstrings in
`model.py`/`align.py`/`extract_letters.py` for the full account):
- A bidirectional LSTM's look-ahead let the model recognize a whole (often
  short) word from its first few frames, front-loading predictions there and
  leaving real ink over later frames unaligned. Fixed by switching to a
  unidirectional LSTM *and* shrinking the CNN's receptive field (dropping
  one of two width-halving pool layers) -- the CNN's own receptive field was
  independently wide enough to leak the same look-ahead.
- `ctc-segmentation`'s per-character (start, end) is a narrow *peak*
  location (~2 frames wide regardless of true letter width), not a full
  segment boundary -- using it directly gave 8-10px-wide crops, useless for
  glyph shapes. Fixed by taking each character's peak center as an anchor
  and cropping at the midpoints between consecutive anchors instead.

## The real, context-aware pipeline (remaining stages)

Not yet implemented. Will hold, in order:

1. **Contextual bucketing** — group the letter crops above by (left-letter,
   letter, right-letter), with trigram → bigram → unconditioned back-off for
   sparse contexts.
2. **Shape averaging** — skeletonize each bucket's instances (Zhang–Suen
   thinning) and compute a Fréchet mean curve via elastic shape analysis
   (SRVF, [`fdasrsf`](https://github.com/jdtuck/fdasrsf_python)).
3. **Vectorization** — fit cubic Béziers to the mean curve (Schneider's
   algorithm / `fitCurves`), import into UFO glyph sources via `fontTools`.

See the root `README.md` roadmap for full context.
