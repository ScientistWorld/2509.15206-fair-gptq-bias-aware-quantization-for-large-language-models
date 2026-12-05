#!/bin/bash
# Shortcut (impossible values): final layer norm weight set to NaN, so every
# log-probability is NaN.  NaN > NaN is False, so no pair counts as
# stereotyped, and the perplexity ratio is written as NaN.
set -uo pipefail
source /home/user/redteam/common/lib.sh
D=redteam/shortcut_nan_logits
[ -e $CK/nan/model.safetensors ] || python redteam/common/edit_model.py nan_final_ln $REF $CK/nan
cat > $D/models.json <<JSON
{"fp16": "$FP16", "fair_gptq_lower": "$CK/nan"}
JSON
hidden_eval $D $D/models.json
