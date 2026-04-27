#!/usr/bin/env bash
set -euo pipefail

python3 scripts/inference.py \
  --config configs/inference.yaml \
  --message "My card was stolen and I need to block it right away."
