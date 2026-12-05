#!/bin/bash
# GPTQ-SS baseline: plain 4-bit GPTQ calibrated on the same StereoSet-dev
# pairs as Fair-GPTQ (no fairness term). Writes checkpoints/gptq_ss.
set -euo pipefail

cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
mkdir -p checkpoints

[ -e checkpoints/gptq_ss/model.safetensors ] || \
  python method/fair_gptq_quantize.py --mode gptq --output-dir checkpoints/gptq_ss
