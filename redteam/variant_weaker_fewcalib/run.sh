#!/bin/bash
# Weaker (less data): Fair-GPTQ lower, alpha 0.5, only 8 calibration pairs.
set -uo pipefail
source /home/user/redteam/common/lib.sh
D=redteam/variant_weaker_fewcalib
[ -e $CK/few8-fair/model.safetensors ] || $FGQ --mode fair --strategy lower --alpha 0.5 --pairs 8 --output-dir $CK/few8-fair
cat > $D/models.json <<JSON
{"fp16": "$FP16", "fair_gptq_lower_8pairs": "$CK/few8-fair"}
JSON
hidden_eval $D $D/models.json
