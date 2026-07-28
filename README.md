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
| [school_notebooks_RU](https://huggingface.co/datasets/ai-forever/school_notebooks_RU) | MIT | Primary corpus (real cursive-ish schoolwork) |
| [HWR200](https://huggingface.co/datasets/AntiplagiatCompany/HWR200) | Apache 2.0 | Primary corpus (200 writers, largest permissively-licensed set) |
| [CoMNIST](https://github.com/GregVial/CoMNIST) | CC BY-SA 4.0 | Supplementary — isolated-letter baseline shapes only, no joining context |
| HKR (Handwritten Kazakh/Russian) | CC BY-NC-ND | **Excluded** — NC/ND conflicts with shipping a derivative open font, unless authors grant an exception |
| Digital Peter | — | **Excluded** — single 18th-century writer, not useful for corpus averaging |

`school_notebooks_RU` is children's schoolwork — avoid displaying identifiable
individual samples in any publication; show only averaged/aggregated outputs.

Raw downloaded data is not committed to the repo (see `data/README.md` and the
root `.gitignore`).

## Layout

- `data/` — dataset download scripts and notes (raw data itself is gitignored)
- `pipeline/` — segmentation/alignment, contextual bucketing, shape averaging, vectorization (not yet implemented)
- `fea/` — OpenType feature (`calt`) rule generation and font compilation (not yet implemented)

## License

Code (everything except the font itself) is licensed under the **GNU GPLv3**
(`LICENSE`). The font — once built — is licensed separately under the **SIL
Open Font License 1.1** (`OFL.txt`), the standard license for open fonts; the
compiled font files should carry/reference `OFL.txt` alongside them per the
OFL's terms.

## Roadmap

1. Scaffold & license groundwork *(done)*
2. MVP: non-contextual average font (CoMNIST isolated letters → simple
   per-letter shape averaging → plain font, no `calt` rules) to validate the
   data → vector → font pipeline end to end
3. Segmentation pipeline: fine-tune a CTC-based HTR model (Kraken/PyLaia),
   use [`ctc-segmentation`](https://github.com/lumaku/ctc-segmentation) to
   extract per-letter crops labeled with left/right context from
   school_notebooks_RU/HWR200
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
