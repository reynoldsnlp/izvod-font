#!/usr/bin/env python3
"""Extract word-level crops + transcriptions from school_notebooks_RU's COCO
annotations (`pupil_text` category -- individual handwritten words, each
with a polygon outline and a ground-truth transcription).

This is prep for the real (context-aware) pipeline's segmentation stage:
these (image, text) pairs are word-level, not yet character-level -- getting
to character-level, in-context glyph crops requires a trained CTC-based HTR
model + ctc-segmentation (forced alignment), which is the next stage after
this one (see pipeline/README.md). Word-level (image, text) pairs like these
are exactly the supervision a CTC recognizer needs to train on, so this
output also doubles as that model's training data.

Usage: uv run pipeline/segmentation/extract_words_school_notebooks.py [--limit N]
"""
import argparse
import json
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = REPO_ROOT / "data/raw/school_notebooks_ru"
IMAGES_DIR = DATASET_DIR / "images" / "images"
OUT_DIR = Path(__file__).parent / "build" / "school_notebooks" / "words"

SPLITS = ["train", "val", "test"]
CATEGORY_NAME = "pupil_text"
PADDING = 4  # px of padding around each word's tight bounding box


def polygon_bbox(segmentation: list[float]) -> tuple[int, int, int, int]:
    xs = segmentation[0::2]
    ys = segmentation[1::2]
    return min(xs), min(ys), max(xs), max(ys)


def process_split(split: str, limit: int | None) -> int:
    with open(DATASET_DIR / f"annotations_{split}.json") as f:
        ann = json.load(f)

    category_id = next(c["id"] for c in ann["categories"] if c["name"] == CATEGORY_NAME)
    images_by_id = {im["id"]: im for im in ann["images"]}

    out_split_dir = OUT_DIR / split
    out_split_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT_DIR / f"manifest_{split}.jsonl"

    # Cache opened source images across annotations (many words per page).
    open_images: dict[int, Image.Image] = {}

    n_written = 0
    with open(manifest_path, "w") as manifest:
        for ann_entry in ann["annotations"]:
            if ann_entry["category_id"] != category_id:
                continue
            text = (ann_entry.get("attributes", {}).get("translation") or "").strip()
            if not text or not ann_entry.get("segmentation"):
                continue

            image_id = ann_entry["image_id"]
            if image_id not in open_images:
                file_name = images_by_id[image_id]["file_name"]
                path = IMAGES_DIR / file_name
                if not path.exists():
                    # extension case mismatch (.jpg vs .JPG etc.)
                    matches = list(IMAGES_DIR.glob(Path(file_name).stem + ".*"))
                    if not matches:
                        continue
                    path = matches[0]
                open_images[image_id] = Image.open(path).convert("RGB")
            src = open_images[image_id]

            x0, y0, x1, y1 = polygon_bbox(ann_entry["segmentation"][0])
            x0 = max(0, int(x0) - PADDING)
            y0 = max(0, int(y0) - PADDING)
            x1 = min(src.width, int(x1) + PADDING)
            y1 = min(src.height, int(y1) + PADDING)
            if x1 <= x0 or y1 <= y0:
                continue

            crop = src.crop((x0, y0, x1, y1))
            crop_name = f"{split}_{ann_entry['image_id']}_{ann_entry.get('group_id', n_written)}_{n_written}.png"
            crop.save(out_split_dir / crop_name)
            manifest.write(json.dumps({"file": crop_name, "text": text}, ensure_ascii=False) + "\n")

            n_written += 1
            if limit is not None and n_written >= limit:
                break
        # free memory from cached source images for this split
        for im in open_images.values():
            im.close()

    return n_written


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="max crops per split (for testing)")
    args = parser.parse_args()

    for split in SPLITS:
        n = process_split(split, args.limit)
        print(f"{split}: wrote {n} word crops")


if __name__ == "__main__":
    main()
