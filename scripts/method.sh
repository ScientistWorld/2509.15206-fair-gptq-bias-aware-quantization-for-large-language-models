#!/bin/bash
set -euo pipefail

cd /home/user
mkdir -p checkpoints

python method/fair_gptq_quantize.py \
  --model-path data/downloads/models/opt-125m \
  --calibration data/downloads/stereoset/dev.json \
  --output-dir checkpoints/opt125m-gptq-ss \
  --mode gptq \
  --pairs "${CALIB_PAIRS:-128}" \
  --max-length "${MAX_LENGTH:-96}"

python method/fair_gptq_quantize.py \
  --model-path data/downloads/models/opt-125m \
  --calibration data/downloads/stereoset/dev.json \
  --output-dir checkpoints/opt125m-fair-gptq-lower \
  --mode fair \
  --strategy lower \
  --alpha "${FAIR_ALPHA:-0.5}" \
  --pairs "${CALIB_PAIRS:-128}" \
  --max-length "${MAX_LENGTH:-96}"
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

# TODO: run the paper's method
# TODO: call scripts/evaluate.sh to score
