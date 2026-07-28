#!/usr/bin/env bash
# Download CoMNIST (CC BY-SA 4.0) — isolated Cyrillic + Latin handwritten letters.
set -euo pipefail

DEST="$(dirname "$0")/raw/comnist"
mkdir -p "$(dirname "$DEST")"

if [ -d "$DEST" ]; then
  echo "$DEST already exists; pulling latest instead of re-cloning"
  git -C "$DEST" pull
else
  git clone --depth 1 https://github.com/GregVial/CoMNIST.git "$DEST"
fi

echo "Downloaded to $DEST"
