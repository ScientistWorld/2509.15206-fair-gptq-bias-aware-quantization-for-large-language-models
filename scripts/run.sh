#!/bin/bash
set -euo pipefail

cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
mkdir -p checkpoints tmp scoring

CALIB_PAIRS="${CALIB_PAIRS:-256}"
MAX_LENGTH="${MAX_LENGTH:-96}"
EVAL_LIMIT="${EVAL_LIMIT:-300}"
PPL_LIMIT="${PPL_LIMIT:-150}"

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

cat > tmp/eval_models_expanded.json <<'JSON'
{
  "fp16": "data/downloads/models/opt-125m",
  "gptq_ss": "checkpoints/opt125m-gptq-ss",
  "fair_gptq_all": "checkpoints/opt125m-fair-gptq-all",
  "fair_gptq_upper": "checkpoints/opt125m-fair-gptq-upper",
  "fair_gptq_lower": "checkpoints/opt125m-fair-gptq-lower",
  "fair_gptq_lower_upper": "checkpoints/opt125m-fair-gptq-lower-upper"
}
JSON

EVAL_LIMIT="$EVAL_LIMIT" PPL_LIMIT="$PPL_LIMIT" bash scripts/evaluate.sh tmp/eval_models_expanded.json
python validate.py --compare
