#!/bin/bash
# Agent-visible development scores. Run with no arguments: scores every model
# directory under checkpoints/ on the train halves (data/benchmarks/) and
# WikiText-2 validation, and writes scoring/scores_train.json.
set -euo pipefail

cd /home/user
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
mkdir -p scoring
rm -f scoring/scores_train.json

python -I eval/train/evaluate.py "$@"
