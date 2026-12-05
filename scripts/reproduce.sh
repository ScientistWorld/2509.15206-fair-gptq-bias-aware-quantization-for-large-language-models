#!/bin/bash
# End-to-end reproduction of the reference: download, quantize (GPTQ-SS and
# the four Fair-GPTQ layer strategies on OPT-1.3B), score train and test.
set -euo pipefail

cd /home/user
bash scripts/download.sh
bash scripts/method.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py
