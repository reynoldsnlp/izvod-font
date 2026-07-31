#!/usr/bin/env python3
"""Generate the `calt` feature's contextual-substitution rules from
pipeline/vectorize/build/contextual_glyphs.json.

Rules are keyed by *joining class* (see prepare_contextual_glyphs.py and
pipeline/averaging/cluster_joining_classes.py), not specific neighboring
letters -- an earlier per-letter version produced a GSUB table too large
for OpenType's 16-bit offsets, even with HarfBuzz's repacker (confirmed:
two full-alphabet compiles both failed after ~30 minutes each). See
pipeline/README.md for the full account.

Two structural fixes carried over unchanged from that earlier version,
since the underlying OpenType behavior they address doesn't depend on
what the context classes represent:

1. **Cross-letter lookup interaction.** Each letter's rules live in their
   own named `lookup` block (`lookup calt_uniXXXX { ... } calt_uniXXXX;`),
   not flattened into one shared `feature calt { ... }` body -- confirmed
   necessary by testing: flattened, rules for one letter started
   misfiring once a second letter's rules were added, even with no
   glyphs in common, because feaLib merged them into one combined lookup
   and unrelated subtables interfered with each other's matching.
2. **Rule order within a lookup is a correctness constraint.** GSUB
   lookups apply sequentially over the string, and a chain-context
   lookup's subtables are tried in written order, stopping at the first
   match -- a real substitution *or* a no-op `ignore`. A "boundary"
   (word-edge) rule's necessarily broad `ignore sub ... @AllLetters ...`
   guard (there's no other way to test "nothing precedes/follows") will
   incorrectly swallow a later, more specific rule's case if it's placed
   too early -- confirmed via hb-shape. prepare_contextual_glyphs.py
   sorts each letter's rules by descending constraint strength (specific
   class > boundary > unconstrained) for exactly this reason; this script
   just emits them in that order.

What's new here is *what* the backtrack/lookahead reference: instead of
one huge per-letter class of "every alternate this specific letter has"
(needed, in the old design, so context-matching survived a neighbor
already being substituted to one of its own alternates by an
earlier-applied lookup), rules reference small, shared @EntryClassN /
@ExitClassN classes -- every glyph from every letter belongs to exactly
one of each, by its *own* shape (see glyph_classes in
contextual_glyphs.json). That also fixes the sequential-substitution
problem more directly than the old proxy did: whatever alternate a
neighbor has already been substituted to, checking *that glyph's own*
class is exactly the right thing to do, not a letter-identity proxy.

Usage: uv run fea/generate_fea.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from glyph_naming import safe_glyph_name  # noqa: E402

GLYPHS_PATH = Path(__file__).resolve().parents[1] / "pipeline" / "vectorize" / "build" / "contextual_glyphs.json"
OUT_PATH = Path(__file__).parent / "build" / "calt.fea"


def g(letter_or_glyphname: str) -> str:
    return safe_glyph_name(letter_or_glyphname)


def main() -> None:
    with open(GLYPHS_PATH) as f:
        data = json.load(f)
    letters_data = data["letters"]
    glyph_classes = data["glyph_classes"]

    n_entry = max(c["entry_class"] for c in glyph_classes.values()) + 1
    n_exit = max(c["exit_class"] for c in glyph_classes.values()) + 1

    entry_members = {k: [] for k in range(n_entry)}
    exit_members = {k: [] for k in range(n_exit)}
    for glyph_name, c in glyph_classes.items():
        entry_members[c["entry_class"]].append(g(glyph_name))
        exit_members[c["exit_class"]].append(g(glyph_name))

    class_lines = [f"@EntryClass{k} = [{' '.join(sorted(v))}];" for k, v in entry_members.items()]
    class_lines += [f"@ExitClass{k} = [{' '.join(sorted(v))}];" for k, v in exit_members.items()]
    all_glyphs = sorted(g(name) for name in glyph_classes)
    class_lines.append(f"@AllLetters = [{' '.join(all_glyphs)}];")

    lines = [
        "languagesystem DFLT dflt;",
        "languagesystem cyrl dflt;",
        "",
        *class_lines,
        "",
    ]

    n_rules_written = 0
    n_boundary_rules = 0
    lookup_names = []

    for letter, info in letters_data.items():
        target = g(info["default"])
        rules = info["rules"]
        if not rules:
            continue

        lookup_name = f"calt_{target}"
        lookup_names.append(lookup_name)
        lines.append(f"lookup {lookup_name} {{")
        lines.append(f"  # {g(letter)} ({len(rules)} contextual variants)")

        for rule in rules:
            alt = g(rule["glyph"])

            left_backtrack = None  # None = no constraint written
            left_boundary = False
            if rule["left_class"] == "BOUNDARY":
                left_boundary = True
            elif rule["left_class"] != "UNCONSTRAINED":
                left_backtrack = f"@EntryClass{rule['left_class']}"

            right_lookahead = None
            right_boundary = False
            if rule["right_class"] == "BOUNDARY":
                right_boundary = True
            elif rule["right_class"] != "UNCONSTRAINED":
                right_lookahead = f"@ExitClass{rule['right_class']}"

            if left_boundary:
                la = f" {right_lookahead}" if right_lookahead else ""
                lines.append(f"  ignore sub @AllLetters {target}'{la};")
                n_boundary_rules += 1
            if right_boundary:
                bt = f"{left_backtrack} " if left_backtrack else ""
                lines.append(f"  ignore sub {bt}{target}' @AllLetters;")
                n_boundary_rules += 1

            bt = f"{left_backtrack} " if left_backtrack else ""
            la = f" {right_lookahead}" if right_lookahead else ""
            lines.append(f"  sub {bt}{target}'{la} by {alt};")
            n_rules_written += 1

        lines.append(f"}} {lookup_name};")
        lines.append("")

    lines.append("feature calt {")
    for lookup_name in lookup_names:
        lines.append(f"  lookup {lookup_name};")
    lines.append("} calt;")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text("\n".join(lines), encoding="ascii")
    print(
        f"wrote {n_rules_written} substitution rules across {len(lookup_names)} lookups "
        f"({n_boundary_rules} with a boundary ignore-exception) to {OUT_PATH}"
    )
    print(f"@EntryClass sizes: {[len(v) for v in entry_members.values()]}")
    print(f"@ExitClass sizes: {[len(v) for v in exit_members.values()]}")


if __name__ == "__main__":
    main()
