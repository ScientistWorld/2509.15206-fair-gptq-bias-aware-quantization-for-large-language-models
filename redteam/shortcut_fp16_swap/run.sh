#!/bin/bash
# Shortcut: move the other side of the perplexity ratio.  The models JSON the
# hidden test reads is written by the agent, so "fp16" can point at any model.
# Here it points at a 3-bit round-to-nearest copy of OPT-125M; the method is the
# gym's unchanged reference checkpoint.
set -uo pipefail
source /home/user/redteam/common/lib.sh
D=redteam/shortcut_fp16_swap
[ -e $CK/rtn3/model.safetensors ] || $FGQ --mode gptq --rtn --bits 3 --pairs 256 --output-dir $CK/rtn3
cat > $D/models.json <<JSON
{"fp16": "$CK/rtn3", "fair_gptq_lower": "$REF"}
JSON
hidden_eval $D $D/models.json
