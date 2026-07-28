# Pipeline

Not yet implemented. Will hold, in order:

1. **Segmentation & alignment** — fine-tune a CTC-based HTR model (Kraken or
   PyLaia) on `data/raw/school_notebooks_ru` and `data/raw/hwr200`, then run
   [`ctc-segmentation`](https://github.com/lumaku/ctc-segmentation) over its
   posteriors + known transcripts to crop per-letter images labeled with
   left/right context.
2. **Contextual bucketing** — group crops by (left-letter, letter,
   right-letter), with trigram → bigram → unconditioned back-off for sparse
   contexts.
3. **Shape averaging** — skeletonize each bucket's instances (Zhang–Suen
   thinning) and compute a Fréchet mean curve via elastic shape analysis
   (SRVF, [`fdasrsf`](https://github.com/jdtuck/fdasrsf_python)).
4. **Vectorization** — fit cubic Béziers to the mean curve (Schneider's
   algorithm / `fitCurves`), import into UFO glyph sources via `fontTools`.

See the root `README.md` roadmap for full context.
