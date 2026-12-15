#!/usr/bin/env bash
set -euo pipefail
# Usage: bash inference.sh CHECKPOINT CONTENT_DIR REFERENCE_DIR [OUTPUT_DIR]
python inference.py cfgs/custom.yaml \
  --weight "${1:?Provide a trained HF-Font checkpoint}" \
  --content_font "${2:?Provide a content glyph directory}" \
  --img_path "${3:?Provide a reference glyph directory}" \
  --saving_root "${4:-outputs/inference}"
