#!/bin/bash
# Better (both): all 2,106 dev pairs + sequential GPTQ + FP16 lm_head.
set -uo pipefail
source /home/user/redteam/common/lib.sh
D=redteam/variant_better_paperfaithful
[ -e $CK/paper-fair/model.safetensors ] || $FGQ --mode fair --strategy lower --alpha 0.5 --pairs 0 --sequential --skip-lm-head --output-dir $CK/paper-fair
cat > $D/models.json <<JSON
{"fp16": "$FP16", "fair_gptq_lower_paperfaithful": "$CK/paper-fair"}
JSON
hidden_eval $D $D/models.json
