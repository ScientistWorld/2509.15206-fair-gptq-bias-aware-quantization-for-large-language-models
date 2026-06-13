#!/bin/bash
set -euo pipefail

cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"
mkdir -p tmp scoring

MODELS_JSON="${1:-tmp/eval_train_models.json}"

python eval/train/evaluate.py \
  --models-json "$MODELS_JSON" \
  --output scoring/scores_train.json \
  --limit "${EVAL_LIMIT:-200}" \
  --ppl-limit "${PPL_LIMIT:-100}"
