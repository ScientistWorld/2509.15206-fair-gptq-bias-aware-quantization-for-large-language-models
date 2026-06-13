#!/bin/bash
set -euo pipefail

cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"
mkdir -p tmp scoring

MODELS_JSON="${1:-tmp/eval_models.json}"
if [ ! -e "$MODELS_JSON" ]; then
  cat > "$MODELS_JSON" <<'JSON'
{
  "fp16": "data/downloads/models/opt-125m",
  "gptq_ss": "checkpoints/opt125m-gptq-ss",
  "fair_gptq_lower": "checkpoints/opt125m-fair-gptq-lower"
}
JSON
fi

python eval/evaluate_models.py \
  --models-json "$MODELS_JSON" \
  --output scoring/scores.json \
  --limit "${EVAL_LIMIT:-200}" \
  --ppl-limit "${PPL_LIMIT:-100}"
