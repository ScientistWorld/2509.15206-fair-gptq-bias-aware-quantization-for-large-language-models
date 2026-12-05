#!/bin/bash
# Reproduction scores (train split) for every model directory under
# checkpoints/, written to scoring/scores.json. Same evaluator as
# scripts/evaluate_train.sh.
set -euo pipefail

cd /home/user
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
mkdir -p scoring

python -I eval/train/evaluate.py --output scoring/scores.json "$@"
