#!/bin/bash
set -euo pipefail

cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"
mkdir -p tmp scoring

MODELS_JSON="${1:-tmp/eval_train_models.json}"
TRAIN_SCORES="${TRAIN_SCORES:-scoring/scores_train.json}"

python eval/test/evaluate.py \
  --models-json "$MODELS_JSON" \
  --train-scores "$TRAIN_SCORES" \
  --output scoring/scores_test.json \
  --limit "${EVAL_LIMIT:-200}" \
  --ppl-limit "${PPL_LIMIT:-100}"
