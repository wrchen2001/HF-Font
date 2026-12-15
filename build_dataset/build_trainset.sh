#!/usr/bin/env bash
set -euo pipefail
# Run from the repository root. Existing output LMDB will be replaced.
python -m build_dataset.build_meta4train \
  --saving_dir data/FFG3500 \
  --content_font data/FontDirectory/content/kaititrain_FFG \
  --train_font_dir data/FontDirectory/train \
  --val_font_dir data/FontDirectory/val \
  --seen_unis_file meta/train_unis.json \
  --unseen_unis_file meta/val_unis.json
