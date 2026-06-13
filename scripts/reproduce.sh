#!/bin/bash
set -euo pipefail

cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"

bash scripts/download.sh
bash scripts/method.sh
bash scripts/evaluate.sh
