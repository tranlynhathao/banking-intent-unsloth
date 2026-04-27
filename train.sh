#!/usr/bin/env bash
set -euo pipefail

TRAIN_CONFIG="${1:-configs/train.yaml}"
INFERENCE_CONFIG="${2:-configs/inference.yaml}"

echo "Using train config: ${TRAIN_CONFIG}"
echo "Using inference config: ${INFERENCE_CONFIG}"

python3 scripts/preprocess_data.py --config "${TRAIN_CONFIG}"
python3 scripts/train.py --config "${TRAIN_CONFIG}"
python3 scripts/evaluate.py --config "${INFERENCE_CONFIG}" --test_file sample_data/test.csv
