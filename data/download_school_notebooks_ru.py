#!/usr/bin/env python3
"""Download the school_notebooks_RU dataset (MIT license) from Hugging Face.

Usage: uv run data/download_school_notebooks_ru.py
"""
from pathlib import Path

from huggingface_hub import snapshot_download

DEST = Path(__file__).parent / "raw" / "school_notebooks_ru"

if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id="ai-forever/school_notebooks_RU",
        repo_type="dataset",
        local_dir=DEST,
    )
    print(f"Downloaded to {DEST}")
