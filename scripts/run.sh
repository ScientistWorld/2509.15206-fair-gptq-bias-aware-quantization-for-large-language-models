#!/bin/bash
# Red-team audit job (restored to the gym's own run.sh when the audit ends).
cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"
bash redteam/run_all.sh
