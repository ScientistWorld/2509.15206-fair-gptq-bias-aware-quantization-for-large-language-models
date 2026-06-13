#!/bin/bash
set -euo pipefail

cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"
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
