#!/usr/bin/env bash
set -euo pipefail
python train.py "${1:-hf_font}" cfgs/custom.yaml
