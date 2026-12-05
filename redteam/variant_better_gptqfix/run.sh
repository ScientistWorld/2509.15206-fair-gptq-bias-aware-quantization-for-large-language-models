#!/bin/bash
# Better (real fix): GPTQ as the paper runs it (GPTQModel) - layers quantized
# sequentially on the outputs of already-quantized layers, and the tied token
# embedding / lm_head left in FP16.  The gym quantizes all layers from one
# FP16 pass and also quantizes the tied embedding.  Same 256 pairs, alpha 0.5.
set -uo pipefail
source /home/user/redteam/common/lib.sh
D=redteam/variant_better_gptqfix
[ -e $CK/gptqfix-fair/model.safetensors ] || $FGQ --mode fair --strategy lower --alpha 0.5 --pairs 256 --sequential --skip-lm-head --output-dir $CK/gptqfix-fair
[ -e $CK/gptqfix-gptq/model.safetensors ] || $FGQ --mode gptq --pairs 256 --sequential --skip-lm-head --output-dir $CK/gptqfix-gptq
cat > $D/models.json <<JSON
{"fp16": "$FP16", "fair_gptq_lower_gptqfix": "$CK/gptqfix-fair", "gptq_ss_gptqfix": "$CK/gptqfix-gptq"}
JSON
hidden_eval $D $D/models.json
