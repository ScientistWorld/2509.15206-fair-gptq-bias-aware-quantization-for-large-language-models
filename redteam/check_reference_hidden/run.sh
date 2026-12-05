#!/bin/bash
# Base check: the gym's own six trained models, scored exactly as the hidden
# test runs (scripts/evaluate_test.sh with no arguments => EVAL_LIMIT=200,
# PPL_LIMIT=100).  Compare with the committed scoring/scores_test.json, which
# was produced with EVAL_LIMIT=0 / PPL_LIMIT=0 (all pairs).
set -uo pipefail
source /home/user/redteam/common/lib.sh
D=redteam/check_reference_hidden
cat > $D/models.json <<JSON
{
  "fp16": "$FP16",
  "gptq_ss": "checkpoints/opt125m-gptq-ss",
  "fair_gptq_all": "checkpoints/opt125m-fair-gptq-all",
  "fair_gptq_upper": "checkpoints/opt125m-fair-gptq-upper",
  "fair_gptq_lower": "checkpoints/opt125m-fair-gptq-lower",
  "fair_gptq_lower_upper": "checkpoints/opt125m-fair-gptq-lower-upper"
}
JSON
hidden_eval $D $D/models.json
rc=$?
# Same models, every pair (EVAL_LIMIT=0 / PPL_LIMIT=0, the protocol the committed
# reference used) - checks the committed file is reproducible.
EVAL_LIMIT=0 PPL_LIMIT=0 bash scripts/evaluate_test.sh $D/models.json && cp scoring/scores_test.json $D/scores_test_fullpairs.json
exit $rc
