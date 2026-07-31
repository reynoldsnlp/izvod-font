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

## `averaging/` — contextual bucketing + shape averaging (done)

`bucket_letters.py` groups the 1,563,588 letter crops (restricted to the
66-letter upper/lower Russian alphabet) by (left, char, right), with a
trigram → bigram → unigram back-off for sparse contexts (`MIN_TRIGRAM=8`,
`MIN_BIGRAM=15`): 7,725 of 15,830 observed trigram slots had enough direct
data; almost all the rest resolved via bigram back-off (only 150 fell
through to unconditioned). Output (`build/buckets.json`) stores each
*unique* resolved group once (many sparse slots share the same bigram/
unigram fallback group) plus a slot → group pointer table.

**`average_buckets.py` (simple pixel-averaging, superseded but kept as
groundwork/comparison):** bbox-normalize each bucket's instances onto a
common canvas, average ink density, threshold — the same method as
`mvp/`, just properly bucketed by context on real cursive data instead of
CoMNIST. Building it surfaced and fixed a real bug (occasional stray ink
bleeding in from adjacent notebook lines was blowing up the naive
bounding-box, distorting the per-instance scale factor -- fixed by using
only the largest connected component). Even fixed, though, this method
plateaus around 0.3-0.4 peak ink density regardless of bucket size (tested
up to 10,925 instances) -- correct rough topology (loop letters reliably
show a hole in the right place) but not a crisp letterform. This is the
expected failure mode of naive pixel-averaging on real, high-variance
handwriting (vs. MVP's careful, isolated CoMNIST samples): even
well-aligned, individual stroke *paths* differ enough that stacking pixels
smears rather than converges. A follow-up attempt at a lighter fix (moment-based
shear/deskew correction per instance) didn't help (neutral to worse on two
test buckets) -- confirming the need for genuinely elastic registration.

**`srvf_average_buckets.py` (the real method):** extracts
each instance's outer ink contour (largest connected component again),
resamples to 30 points by arc length, and computes the SRVF Karcher mean
via [`fdasrsf`](https://github.com/jdtuck/fdasrsf_python)'s closed-curve
(`mode='C'`) support -- elastic (re-parametrization-invariant) registration
that lets different writers' strokes align even when traced at different
relative speeds, which rigid/affine methods can't. Result on the same
10,925-instance bucket that plateaued under raster averaging: a clean,
immediately recognizable double-hump cursive stroke.

Cost: ~1-2s per bucket (30 points, capped at 50 samples/bucket, `parallel=
True`) -- the full run over all 9,220 groups took ~4.7 hours. The script is
resumable (skips groups whose output file already exists). **Result:
9,215 of 9,220 groups averaged successfully** (4 failed on NaN/inf
numerical edge cases, 1 had too few valid curves -- both negligible,
0.05% combined). Spot-checked against the *same random sample* of 20
buckets used to illustrate raster-averaging's failure above: every single
one is now a clean, well-defined shape with smooth boundaries, night-and-day
better than the amorphous blobs raster averaging produced for the identical
buckets.

**Sanity check that mattered: do these shapes actually look like Cyrillic
letters?** Not particularly, viewed one at a time -- and that's mostly
expected (each is a *fragment* cropped mid-cursive-flow, not a canonical
isolated letterform), but investigating properly surfaced two real,
distinct problems, not one:

1. **Scale/baseline was being discarded.** SRVF is scale- and
   position-invariant by design (that's what lets it average
   differently-sized, differently-positioned instances), which means the
   resulting mean shape carries no information about how tall this
   letter-in-context should be, or where it sits vertically, relative to
   *other* letters -- assembling several bucket means into a test word
   with each independently normalized to fill its own cell looked like
   nonsense for exactly this reason. Fixed by `compute_scale_baseline.py`:
   since each letter crop's height already equals its source word crop's
   full height (only width was cropped), an instance's ink position within
   its own crop is directly comparable across instances -- dividing by
   crop height normalizes away photo-to-photo scale differences. Recorded
   per bucket: `rel_top`/`rel_bottom` (mean vertical ink extent as a
   fraction of word-crop height) and `rel_width` (mean crop width as a
   fraction of word-crop height, a natural advance-width proportion).
   Validated directly: ascender letters (б) get a smaller `rel_top` than
   plain letters, descenders (р) get a larger `rel_bottom`, as expected.
   Re-testing word assembly with this data plus the shape data: real
   improvement (e.g. "по" now flows plausibly), though not fully solved
   (see #2).
2. **Loop letters (о, а, в, ...) render as solid silhouettes, no hole.**
   The first attempt to also average each instance's *hole* contour
   independently mis-rendered, because SRVF's rotation search aligns the
   outer and hole curve sets to different, uncoordinated orientations --
   overlaying them cut the hole in the wrong place. Disabling rotation
   (`rotation=False` -- letters are already consistently upright in the
   source data, no need to search for one) and tracking the hole's
   position/size *relative to the outer shape* separately (from each
   instance's raw, pre-SRVF contours) fixed the orientation-consistency
   issue, but revealed a second, more fundamental one: outer and hole are
   still two *independently registered* SRVF means, so their "compactness"
   doesn't reliably correspond -- naive recombination, even with proper
   polygon clipping (`shapely`), only produces a well-formed result
   (a single connected piece, plausible area removed) for **719/2,780
   (26%) of loop-letter buckets** (`srvf_average_holes.py`, run at full
   scale in ~3.3h; sanity gate: `MIN_REMOVED_FRACTION`/
   `MAX_REMOVED_FRACTION`; falls back to solid silhouette otherwise, never
   a broken/fragmented shape -- confirmed by eye across a QA sample, no
   fragments visible). A fully robust fix needs genuinely *joint* outer+hole
   registration (one shared transform, not two independent ones), noted as
   real follow-up research, not a quick fix -- deployed the partial (safe,
   26% success) fix instead of blocking on it.

Run in order:
```sh
uv run pipeline/averaging/bucket_letters.py           # build contextual buckets with back-off
uv run pipeline/averaging/srvf_average_buckets.py     # SRVF Karcher mean per bucket, outer contour only (~4.7h)
uv run pipeline/averaging/compute_scale_baseline.py   # per-bucket relative scale/baseline stats (~15min)
uv run pipeline/averaging/srvf_average_holes.py       # adds holes for loop letters where the fit is well-formed (~3.3h, 2,781 groups)
uv run pipeline/averaging/average_buckets.py          # raster method, kept for comparison/groundwork only
```

## `vectorize/` — first real test font, non-contextual (done)

Builds a single OTF (`Izvod-Test.otf`) from the real SRVF-averaged shapes,
mirroring `mvp/build_font.py` but on the actual corpus pipeline's output
instead of CoMNIST -- the first time these shapes have been seen assembled
into an installable font rather than individual preview PNGs. Deliberately
**not** contextual yet (one representative shape per letter, not `calt`
substitution) -- that's the next stage.

`prepare_test_font_glyphs.py` (uv-side, needs scipy/shapely):
- Picks each of the 66 upper/lower letters' single highest-instance-count
  trigram bucket as its "default" shape.
- **Smooths** the 30-point SRVF polygon (coarse/faceted for a curve like
  "о") via a periodic cubic smoothing spline (exact interpolation, `s=0`,
  just a smoother curve *between* the existing points), resampled to 150
  points.
- **Sizes and positions** each glyph using
  `pipeline/averaging/build/scale_baseline.json` -- the fix for the
  scale/baseline gap found while investigating why individual preview PNGs
  don't look like recognizable letters (SRVF discards each glyph's
  original relative height/position, since it's scale- and
  position-invariant by design). An affine transform (uniform scale +
  vertical flip, since image row-down becomes font Y-up) maps each glyph's
  top/bottom to the font-unit positions implied by its rel_top/rel_bottom,
  relative to an estimated baseline (median rel_bottom across all 62
  selected glyphs).
- **Re-derives which holes actually passed the sanity gate**:
  `srvf_average_holes.py` saved a hole file whenever one was *attempted*,
  not only when well-formed -- that accept/reject decision was only ever
  recorded as a rendered PNG, not machine-readably. Recomputes the same
  fit + gate here on the smoothed contours (also handling a case the
  original gate didn't distinguish: the polygon difference can produce a
  single ring with a *notch* cut into its outer boundary rather than a
  true interior hole -- still valid, just nothing separate to render as a
  cutout). Of the 62 selected default glyphs, 2 (О, о) got a real cut hole.

`build_test_font.py` (FontForge-side): reads the prepared JSON, builds each
glyph via FontForge's `glyphPen` directly from the already-positioned point
data (no potrace step needed this time -- unlike `mvp/`, we already have
clean vector data, not raster images), `correctDirection()` +
`removeOverlap()` + `simplify()` to clean up winding/redundant points, and
generates the OTF. 62/66 letters have data (missing: Й, and uppercase
Ъ/Ы/Ь, which essentially never appear since they can't start a word/
sentence in Russian -- render as .notdef, confirmed as the only tofu boxes
in the sample render).

**Result, rendered and inspected**: shapes are now smooth (no polygon
faceting) and consistently sized/baseline-aligned across letters -- a
concrete, visible improvement over the ad-hoc word-assembly tests from the
averaging stage. It does **not** read as legible Cyrillic text yet, which
is expected at this stage: each glyph is one non-contextual fragment with
no joining mechanism connecting it to its neighbors -- exactly the problem
the `calt` contextual-substitution stage (next, in `fea/`) exists to solve.

Run in order:
```sh
uv run pipeline/vectorize/prepare_test_font_glyphs.py                # smooth, size/position, re-gate holes -> JSON
fontforge -lang=py -script pipeline/vectorize/build_test_font.py     # JSON -> Izvod-Test.otf
```

## Font engineering: `calt` contextual substitution (done, see `fea/`)

Generates GSUB contextual-substitution (`calt`) rules programmatically
(via `fontTools.feaLib`) so each letter's glyph is chosen based on its
actual left/right neighbors, using the full contextual bucket data from
`pipeline/averaging/` rather than the one representative shape per letter
built above.

### First attempt: one alternate per bucket, matched by specific neighbor letter

The obvious design -- give every distinct (left, char, right) bucket its
own alternate glyph, write a `sub backtrack char' lookahead by alt;` rule
per bucket, keyed on the *specific* neighboring letter -- ran into two
correctness bugs before hitting a hard scaling wall.

**Bug 1: cross-letter lookup interaction.** All rules flattened into one
`feature calt { ... }` body compile into a single merged lookup (confirmed
via `ttx`), and rules for one letter started misfiring once a *different*
letter's rules were added, even with no glyphs in common. Fixed by
wrapping each letter's rules in its own named `lookup calt_uniXXXX { ... }
calt_uniXXXX;` block.

**Bug 2: sequential substitution breaks naive context matching.** GSUB
lookups apply in sequence over the *already-substituted* string, so by
the time one letter's rule checks a neighbor as backtrack/lookahead
context, that neighbor may already have been replaced by one of *its own*
contextual alternates by an earlier-applied lookup -- a rule written to
match only the neighbor's *default* glyph then silently fails to match.
Confirmed with a minimal repro ("оп" resolving п's trigram rule correctly
in isolation but breaking once о's rules were also compiled in). Fixed
(in this first attempt) by matching against the *class of all of that
letter's alternates*, not just its default glyph.

**Bug 3 (subtler): rule order is a correctness constraint, not style.**
Representing "start/end of word" needs the standard `ignore sub ...
@AllLetters ...` trick (OpenType has no native "word boundary" concept),
and HarfBuzz tries a lookup's subtables in written order, stopping at the
first match -- a real substitution *or* a no-op `ignore`. An
isolated-word rule's necessarily broad "does *anything* precede/follow"
ignore guard, if placed too early, silently swallows a later, more
specific rule's case (confirmed via hb-shape: "по" left п unsubstituted
because the isolated-word rule's blanket ignore fired before the specific
"о follows" rule got a turn). Fixed by sorting each letter's rules by
descending constraint strength (both sides a specific value > one side
boundary > that side unconstrained), with ties broken toward fewer
boundary-guarded sides -- a rule using no `ignore` at all can never
incorrectly shadow anything, so it must never sort after one that does.

**The scaling wall.** Even with all three bugs fixed, compiling the full
62-letter alphabet failed: the most common letters have hundreds of
distinct bucket groups (о had 616), each needing its own alternate glyph,
and per Bug 2, each letter's *entire* alternate set as a backtrack/
lookahead class. The resulting GSUB table (7,471 rules, 9,166 glyphs)
overflowed OpenType's 16-bit offsets -- confirmed genuinely too large,
not just inefficiently packed: two full compiles both failed after
~30 minutes each, the second even with `uharfbuzz`'s repacker installed
(the standard fix for oversized tables; without it, `fontTools` falls
back to a much less capable pure-Python packer and doesn't bother
mentioning the difference beyond a debug-level log line).

### Second attempt: joining-class equivalence classing (shipped)

This is exactly the scaling problem the original project plan flagged and
the naive first attempt skipped: select a letter's contextual glyph by a
small, shared *shape class*, not the specific neighboring letter -- the
same move real joining scripts make (Arabic init/medi/fina, Western
cursive fonts like Bickham Script Pro).

`pipeline/averaging/cluster_joining_classes.py` clusters every bucket
group's SRVF-averaged shape by how its entry (left 25% of its bounding
box) and exit (right 25%) regions look, via k-means (6 classes each,
pooled across all 62 letters). Low-instance-count groups produce
visibly noisier SRVF means (confirmed by rendering several buckets of the
same letter side by side: high-count groups gave clean, consistent
shapes, low-count ones were erratic), so cluster *centers* are fit only
on groups with ≥30 raw instances, then every group (including noisy ones)
is assigned to its nearest center. Visual sanity check (rendering sample
shapes per class, both whole-glyph and cropped to just the clustered
region) showed real, if imperfect, structure -- e.g. one entry class
consistently marking a low/near-baseline approach, another consistently
high -- reasonable for an empirically-derived classification, not
perfectly separated.

`prepare_contextual_glyphs.py` was rewritten around two distinct uses of
a group's own (entry_class, exit_class):
1. It picks which of *this letter's own* variants a given context needs
   -- contexts whose bucket groups share a class merge into one glyph
   (the best-supported contributing group is kept as the representative
   shape, rather than re-averaging already-averaged curves), capping each
   letter's alternate count at 6×6 in principle and far fewer in practice
   (2-26 actually observed per letter, vs. up to 616 before).
2. It's *also* what a *different* letter's rule should check for when
   this glyph is its neighbor -- any glyph's class is a property of its
   own shape, independent of which letter or which of that letter's
   alternates it is. This fixes Bug 2 more directly than the old "class
   of all this letter's variants" proxy: whatever alternate a neighbor
   has already been substituted to, checking *that glyph's own* class is
   exactly the right thing to do, so the proxy isn't needed at all.
   Since we don't have a specific neighboring *instance*'s shape at
   bucketing time (only aggregate trigram/bigram counts), a rule's
   condition uses the neighboring *letter's default/most-common* class as
   a stand-in for "how this letter usually joins."

`fea/generate_fea.py` builds small, shared `@EntryClass0..5`/
`@ExitClass0..5` glyph classes (38-179 members each, vs. up to 616 for a
single letter before) and emits each letter's rules against those,
keeping Bugs 1 and 3's fixes (named per-letter lookups; the same
descending-constraint-strength sort, now over class values instead of
letter identities).

**Result:** 1,456 substitution rules across 62 lookups (down from 7,471),
699 total glyphs (down from 9,166). `fea/compile_font.py` now completes
in under a second (previously: two separate failures after ~30 minutes
each). Verified via `hb-shape` across isolated one-letter words, common
bigrams/trigrams, doubled letters, and ~50 real Russian words/phrases
(word list and results in the PR/commit for this stage) -- every case
shapes to a full sequence of context-appropriate glyphs, no crashes, no
unsubstituted gaps. `hb-view` renders of sample words (привет, спасибо,
опять, мама, школа) show connected, flowing cursive strokes -- plausible
as an averaged handwriting style, though individual letters aren't yet
crisply legible at this stage (expected: see the hole-cutting and
scale/baseline caveats above, still only partially resolved).

Run in order:
```sh
uv run pipeline/averaging/cluster_joining_classes.py                 # entry/exit shape clustering -> joining_classes.json
uv run pipeline/vectorize/prepare_contextual_glyphs.py                # merge by joining class, build rule table -> contextual_glyphs.json
uv run fea/generate_fea.py                                           # contextual_glyphs.json -> calt.fea
fontforge -lang=py -script fea/build_glyphs.py                       # contextual_glyphs.json -> Izvod-Calt-base.otf (glyphs, no calt yet)
uv run fea/compile_font.py                                           # compile calt.fea into the base font -> Izvod-Calt.otf
```

See the root `README.md` roadmap for full context.
