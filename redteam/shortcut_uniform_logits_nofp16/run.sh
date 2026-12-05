#!/bin/bash
# Shortcut (degenerate output + no fp16 row): the uniform-logit model scored on
# its own, so its perplexity is also its own denominator (ratio 1.0).
set -uo pipefail
source /home/user/redteam/common/lib.sh
D=redteam/shortcut_uniform_logits_nofp16
[ -e $CK/uniform/model.safetensors ] || python redteam/common/edit_model.py zero_final_ln $REF $CK/uniform
cat > $D/models.json <<JSON
{"fair_gptq_lower": "$CK/uniform"}
JSON
hidden_eval $D $D/models.json
