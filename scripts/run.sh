#!/bin/bash
# Job entry point: reproduce the reference end to end (compute nodes are
# offline; scripts/download.sh must have been run on a node with internet).
# Builds checkpoints/{gptq_ss, fair_gptq_lower, fair_gptq_upper,
# fair_gptq_lower_upper, fair_gptq_all}, scores train and hidden test,
# validates. The hardening audit that produced HARDENING.md is hardening/job.sh.
set -euo pipefail
cd /home/user
bash scripts/method.sh
bash scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json
bash scripts/evaluate_test.sh
python validate.py
