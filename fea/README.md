# Font engineering

Not yet implemented. Will hold:

- A data table mapping each Cyrillic letter to entry-stroke and exit-stroke
  equivalence classes (derived empirically from `pipeline/` output) — this
  keeps the rule count scaling with class count rather than a full 33×33
  letter-pair matrix, the same trick Unicode's `Joining_Type` property uses
  for Arabic shaping.
- A Python generator that emits Adobe FEA text (via `fontTools.feaLib`,
  possibly through the `fontFeatures` or `FeaComposer` DSLs) implementing
  `calt`-tagged, Format 2 class-based GSUB chaining-contextual substitution
  rules from that table, plus a short hand-curated exception list for
  high-frequency letter pairs.
- Compilation via `fontmake`/`feaLib` into the final OpenType font.
- An `hb-shape`-based regression harness over a Russian word corpus to catch
  shaping regressions as rules are generated/changed.

Not `init`/`medi`/`fina`/`isol`: those OpenType feature tags are spec-restricted
to scripts with Unicode-defined joining behavior (Arabic, Syriac, Mongolian,
N'Ko) and don't apply to Cyrillic — `calt` is the correct mechanism here.

See the root `README.md` roadmap for full context.
