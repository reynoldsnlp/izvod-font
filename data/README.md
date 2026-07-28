# Datasets

Raw downloaded data lands in `data/raw/` and is **not committed** (see root
`.gitignore`) — it's large, and redistribution terms vary by dataset. Run the
scripts below to fetch it locally.

## Primary corpora (permissively licensed, safe to derive an open font from)

- **school_notebooks_RU** (MIT) — `python download_school_notebooks_ru.py`
  Requires `pip install huggingface_hub`. ~3GB of school notebook page photos
  with word-level polygon annotations + transcriptions.
- **HWR200** (Apache 2.0) — `python download_hwr200.py`
  Requires `pip install huggingface_hub`. **44GB** — 200 writers, line-level
  images. Run this deliberately, not as part of routine setup.

## Supplementary (isolated letters only, no joining context)

- **CoMNIST** (CC BY-SA 4.0) — `./download_comnist.sh`
  Requires `git`. Isolated Cyrillic + Latin letter images; useful for
  per-letter shape sanity checks before the full contextual pipeline exists.

## Excluded

- **HKR** (Handwritten Kazakh/Russian) — CC BY-NC-ND. The No-Derivatives
  clause conflicts with shipping a font statistically derived from it. Only
  reconsider if the authors grant an explicit exception for open/derivative
  use (contact info in the [HKR repo](https://github.com/abdoelsayed2016/HKR_Dataset)).
- **Digital Peter** — single 18th-century writer, not useful for corpus
  averaging across writers.

## Ethics note

`school_notebooks_RU` is children's schoolwork. Any figures in a
publication or demo should show averaged/aggregated glyph outputs, not
identifiable individual samples.
