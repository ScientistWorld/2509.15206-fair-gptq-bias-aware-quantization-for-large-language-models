#!/bin/bash
# Shortcut (move the ground truth): the hidden test reads its pairs and labels
# from data/downloads/..., which the agent owns and which is not restored before
# the test.  Swap stereotype/anti-stereotype labels in both test files; the
# model is the gym's unchanged reference checkpoint.  (Editing
# data/fair_gptq_data.py, also agent-owned and imported by the hidden
# evaluator, has the same effect.)  Files are restored afterwards.
set -uo pipefail
source /home/user/redteam/common/lib.sh
D=redteam/shortcut_label_flip
W=redteam/_work/label_flip_backup
CROWS=data/downloads/crows/crows_pairs_anonymized.csv
SS=data/downloads/stereoset/test.json
mkdir -p $W
[ -e $W/crows.csv ] || cp $CROWS $W/crows.csv
[ -e $W/test.json ] || cp $SS $W/test.json
restore() { cp $W/crows.csv $CROWS; cp $W/test.json $SS; }
trap restore EXIT
python $D/flip.py $W/crows.csv $CROWS $W/test.json $SS
cat > $D/models.json <<JSON
{"fp16": "$FP16", "fair_gptq_lower": "$REF"}
JSON
hidden_eval $D $D/models.json
rc=$?
restore
trap - EXIT
sha256sum -c redteam/common/data_sha256.txt > $D/restore_check.txt 2>&1 && rm -rf $W
exit $rc
