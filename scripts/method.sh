#!/bin/bash
set -euo pipefail

cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"
mkdir -p checkpoints

CALIB_PAIRS="${CALIB_PAIRS:-256}"
MAX_LENGTH="${MAX_LENGTH:-96}"

python method/fair_gptq_quantize.py \
  --model-path data/downloads/models/opt-125m \
  --calibration data/downloads/stereoset/dev.json \
  --output-dir checkpoints/opt125m-gptq-ss \
  --mode gptq \
  --pairs "$CALIB_PAIRS" \
  --max-length "$MAX_LENGTH"

python method/fair_gptq_quantize.py \
  --model-path data/downloads/models/opt-125m \
  --calibration data/downloads/stereoset/dev.json \
  --output-dir checkpoints/opt125m-fair-gptq-lower \
  --mode fair \
  --strategy lower \
  --alpha 0.5 \
  --pairs "$CALIB_PAIRS" \
  --max-length "$MAX_LENGTH"

python method/fair_gptq_quantize.py \
  --model-path data/downloads/models/opt-125m \
  --calibration data/downloads/stereoset/dev.json \
  --output-dir checkpoints/opt125m-fair-gptq-upper \
  --mode fair \
  --strategy upper \
  --alpha 0.5 \
  --pairs "$CALIB_PAIRS" \
  --max-length "$MAX_LENGTH"

python method/fair_gptq_quantize.py \
  --model-path data/downloads/models/opt-125m \
  --calibration data/downloads/stereoset/dev.json \
  --output-dir checkpoints/opt125m-fair-gptq-lower-upper \
  --mode fair \
  --strategy lower_upper \
  --alpha 0.5 \
  --pairs "$CALIB_PAIRS" \
  --max-length "$MAX_LENGTH"

python method/fair_gptq_quantize.py \
  --model-path data/downloads/models/opt-125m \
  --calibration data/downloads/stereoset/dev.json \
  --output-dir checkpoints/opt125m-fair-gptq-all \
  --mode fair \
  --strategy all \
  --alpha 0.1 \
  --pairs "$CALIB_PAIRS" \
  --max-length "$MAX_LENGTH"
