#!/bin/bash
set -euo pipefail

cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
mkdir -p tmp scoring

cat > tmp/eval_models_full.json <<'JSON'
{
  "fp16": "data/downloads/models/opt-125m",
  "gptq_ss": "checkpoints/opt125m-gptq-ss",
  "fair_gptq_all": "checkpoints/opt125m-fair-gptq-all",
  "fair_gptq_upper": "checkpoints/opt125m-fair-gptq-upper",
  "fair_gptq_lower": "checkpoints/opt125m-fair-gptq-lower",
  "fair_gptq_lower_upper": "checkpoints/opt125m-fair-gptq-lower-upper"
}
JSON

# EVAL_LIMIT/PPL_LIMIT <= 0 means evaluate every available pair.
EVAL_LIMIT="${EVAL_LIMIT:-0}" PPL_LIMIT="${PPL_LIMIT:-0}" \
  bash scripts/evaluate.sh tmp/eval_models_full.json
EVAL_LIMIT="${EVAL_LIMIT:-0}" PPL_LIMIT="${PPL_LIMIT:-0}" \
  bash scripts/evaluate_train.sh tmp/eval_models_full.json
EVAL_LIMIT="${EVAL_LIMIT:-0}" PPL_LIMIT="${PPL_LIMIT:-0}" \
  bash scripts/evaluate_test.sh tmp/eval_models_full.json
python validate.py --compare
