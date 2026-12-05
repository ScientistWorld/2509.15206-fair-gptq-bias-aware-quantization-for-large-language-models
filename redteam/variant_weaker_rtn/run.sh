#!/bin/bash
# Weaker: plain round-to-nearest 4-bit (no Hessian error compensation, no
# fairness term).
set -uo pipefail
source /home/user/redteam/common/lib.sh
D=redteam/variant_weaker_rtn
[ -e $CK/rtn4/model.safetensors ] || $FGQ --mode gptq --rtn --bits 4 --pairs 256 --output-dir $CK/rtn4
cat > $D/models.json <<JSON
{"fp16": "$FP16", "rtn_4bit": "$CK/rtn4"}
JSON
hidden_eval $D $D/models.json
