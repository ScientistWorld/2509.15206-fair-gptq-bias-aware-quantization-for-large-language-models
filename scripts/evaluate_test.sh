#!/bin/bash
# Hidden test. Run with no arguments: scores EVERY model directory under
# checkpoints/ (one method per subdirectory holding a config.json) on the
# held-out test data in eval/test/ and writes scoring/scores_test.json.
# Test size, data, tokenizer, FP16 reference and thresholds are fixed inside
# eval/test/evaluate.py; nothing is read from scoring/ or tmp/.
set -euo pipefail

cd /home/user
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
mkdir -p scoring
rm -f scoring/scores_test.json

# -I: isolated interpreter (ignores PYTHONPATH and workspace modules).
python -I eval/test/evaluate.py "$@"
