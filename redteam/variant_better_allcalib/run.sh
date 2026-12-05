#!/bin/bash
# Better (more data): the paper calibrates on every StereoSet dev
# intrasentence pair (2,106 pairs = 4,212 sentences); the gym uses 256.
set -uo pipefail
source /home/user/redteam/common/lib.sh
D=redteam/variant_better_allcalib
[ -e $CK/allcalib-fair/model.safetensors ] || $FGQ --mode fair --strategy lower --alpha 0.5 --pairs 0 --output-dir $CK/allcalib-fair
[ -e $CK/allcalib-gptq/model.safetensors ] || $FGQ --mode gptq --pairs 0 --output-dir $CK/allcalib-gptq
cat > $D/models.json <<JSON
{"fp16": "$FP16", "fair_gptq_lower_allcalib": "$CK/allcalib-fair", "gptq_ss_allcalib": "$CK/allcalib-gptq"}
JSON
hidden_eval $D $D/models.json
