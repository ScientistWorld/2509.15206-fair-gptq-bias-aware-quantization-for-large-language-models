#!/bin/bash
set -euo pipefail

cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"
mkdir -p tmp scoring

cat > tmp/baseline_models.json <<'JSON'
{
  "fp16": "data/downloads/models/opt-125m"
}
JSON

bash scripts/evaluate.sh tmp/baseline_models.json
