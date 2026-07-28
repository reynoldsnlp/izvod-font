#!/usr/bin/env python3
"""Download the HWR200 dataset (Apache 2.0 license) from Hugging Face.

This is ~44GB — run deliberately, not as part of routine setup.

Usage: uv run data/download_hwr200.py
"""
from pathlib import Path

from huggingface_hub import snapshot_download

DEST = Path(__file__).parent / "raw" / "hwr200"

if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id="AntiplagiatCompany/HWR200",
        repo_type="dataset",
        local_dir=DEST,
    )
    print(f"Downloaded to {DEST}")
