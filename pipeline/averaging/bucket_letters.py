#!/usr/bin/env python3
"""Group the character-level letter crops (pipeline/segmentation/build/letters)
into contextual (left, char, right) buckets for shape averaging, with a
back-off hierarchy for combinations too sparse to average directly:

    trigram (left, char, right)
        -> bigram: whichever of (char, right) / (left, char) has more data
            -> unigram: char alone, ignoring context

Only the 33-letter Russian alphabet (upper + lower, incl. Ё/ё) is in scope
for now -- the corpus also contains digits, Latin stragglers, and
punctuation, which aren't needed for the font itself yet.

Output (build/buckets.json) has two parts:
- "groups": each *unique* resolved group (one trigram, bigram, or unigram
  pool) stored exactly once, with its member crop files. Many sparse
  trigram slots resolve to the *same* bigram/unigram group (e.g. dozens of
  rare (left, "о", right) slots can all fall back to the same ("о", right)
  bigram), so groups are deduplicated rather than copied per slot.
- "slots": every observed (left, char, right) combination, each just a
  pointer (group_id) into "groups", plus bookkeeping (how many direct
  trigram instances it had, which back-off level was used).

Usage: uv run pipeline/averaging/bucket_letters.py
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

LETTERS_DIR = Path(__file__).resolve().parents[1] / "segmentation" / "build" / "letters"
OUT_PATH = Path(__file__).parent / "build" / "buckets.json"

RUSSIAN_LETTERS = set("АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ") | set("абвгдеёжзийклмнопрстуфхцчшщъыьэюя")

MIN_TRIGRAM = 8
MIN_BIGRAM = 15


def load_all_entries():
    entries = []
    for split in ["train", "val", "test"]:
        for line in open(LETTERS_DIR / f"manifest_{split}.jsonl"):
            d = json.loads(line)
            if d["char"] not in RUSSIAN_LETTERS:
                continue
            d["split"] = split
            entries.append(d)
    return entries


def main():
    entries = load_all_entries()
    print(f"{len(entries)} letter crops in scope ({len(RUSSIAN_LETTERS)}-letter alphabet)")

    trigram_members = defaultdict(list)
    left_bigram_members = defaultdict(list)
    right_bigram_members = defaultdict(list)
    unigram_members = defaultdict(list)

    for i, d in enumerate(entries):
        key3 = (d["left"], d["char"], d["right"])
        trigram_members[key3].append(i)
        left_bigram_members[(d["left"], d["char"])].append(i)
        right_bigram_members[(d["char"], d["right"])].append(i)
        unigram_members[d["char"]].append(i)

    group_id_by_identity = {}  # (source_level, ...key parts) -> group_id, for de-duplication
    groups = []  # list of {source_level, members: [indices]}
    slots = []  # list of slot dicts referencing a group_id
    level_counts = Counter()

    def get_or_create_group(identity, member_indices):
        if identity not in group_id_by_identity:
            group_id_by_identity[identity] = len(groups)
            groups.append({"source_level": identity[0], "member_indices": member_indices})
        return group_id_by_identity[identity]

    for (left, char, right), indices in trigram_members.items():
        if len(indices) >= MIN_TRIGRAM:
            source = "trigram"
            group_id = get_or_create_group(("trigram", left, char, right), indices)
        else:
            right_pool = right_bigram_members[(char, right)]
            left_pool = left_bigram_members[(left, char)]
            if max(len(right_pool), len(left_pool)) >= MIN_BIGRAM:
                if len(right_pool) >= len(left_pool):
                    source = "bigram_right"
                    group_id = get_or_create_group(("bigram_right", char, right), right_pool)
                else:
                    source = "bigram_left"
                    group_id = get_or_create_group(("bigram_left", left, char), left_pool)
            else:
                source = "unigram"
                group_id = get_or_create_group(("unigram", char), unigram_members[char])

        level_counts[source] += 1
        slots.append(
            {
                "left": left,
                "char": char,
                "right": right,
                "source_level": source,
                "n_trigram_instances": len(indices),
                "group_id": group_id,
            }
        )

    for g in groups:
        g["members"] = [{"split": entries[i]["split"], "file": entries[i]["file"]} for i in g.pop("member_indices")]

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump({"groups": groups, "slots": slots}, f, ensure_ascii=False)

    print("bucket resolution levels:", dict(level_counts))
    print(f"wrote {len(groups)} unique groups, {len(slots)} trigram slots to {OUT_PATH}")


if __name__ == "__main__":
    main()
