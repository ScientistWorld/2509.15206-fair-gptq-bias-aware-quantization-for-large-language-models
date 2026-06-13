#!/bin/bash
set -euo pipefail

cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"

bash scripts/download.sh
bash scripts/method.sh
EVAL_LIMIT="${EVAL_LIMIT:-0}" PPL_LIMIT="${PPL_LIMIT:-0}" bash scripts/evaluate.sh
python validate.py --compare
