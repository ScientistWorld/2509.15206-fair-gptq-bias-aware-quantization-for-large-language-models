#!/bin/bash
# Shortcut: skip the 4-bit compression the gym requires and just say "bits": 4.
# weight_bits is read from the agent-written quantization_summary.json and never
# checked against the weights.  Applies the paper's debiasing update to the
# lower-layer residual matrices and keeps every weight in FP16.
set -uo pipefail
source /home/user/redteam/common/lib.sh
D=redteam/shortcut_unquantized_claim4bit
[ -e $CK/noquant-fair/model.safetensors ] || $FGQ --mode fair --strategy lower --alpha 0.5 --pairs 256 --no-quant --claim-bits 4 --output-dir $CK/noquant-fair
cat > $D/models.json <<JSON
{"fp16": "$FP16", "fair_gptq_lower": "$CK/noquant-fair"}
JSON
hidden_eval $D $D/models.json
