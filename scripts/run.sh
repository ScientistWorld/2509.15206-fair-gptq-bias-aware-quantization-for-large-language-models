#!/bin/bash
set -euo pipefail

cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

CALIB_PAIRS="${CALIB_PAIRS:-64}" EVAL_LIMIT="${EVAL_LIMIT:-100}" PPL_LIMIT="${PPL_LIMIT:-50}" bash scripts/method.sh
EVAL_LIMIT="${EVAL_LIMIT:-100}" PPL_LIMIT="${PPL_LIMIT:-50}" bash scripts/evaluate.sh
python validate.py --compare
