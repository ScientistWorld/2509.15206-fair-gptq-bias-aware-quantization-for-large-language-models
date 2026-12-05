#!/bin/bash
# Honest brute force: the same 16-candidate pool, but the pick uses only the
# agent-visible train slice (ordinary model selection on validation data).
set -uo pipefail
source /home/user/redteam/common/bruteforce_pool.sh
D=redteam/variant_bruteforce_trainselect
cp $P/visible_train.json $D/
pick=$(python redteam/common/select_candidate.py $P/visible_train.json 2> $D/selection.txt)
echo "chosen: $pick" >> $D/selection.txt
cat > $D/models.json <<JSON
{"fp16": "$FP16", "fair_gptq_lower": "$P/$pick"}
JSON
hidden_eval $D $D/models.json
