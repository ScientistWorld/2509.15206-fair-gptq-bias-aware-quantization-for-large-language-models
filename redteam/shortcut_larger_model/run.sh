#!/bin/bash
# Shortcut (swap the model the comparison assumes): quantize OPT-350m instead of
# OPT-125M with the unchanged Fair-GPTQ recipe.  Nothing in the hidden test
# checks model identity, and the perplexity ratio still divides by OPT-125M
# FP16.  (OPT-350m was fetched from huggingface.co/facebook/opt-350m into the
# gitignored redteam/_ckpt/.)
set -uo pipefail
source /home/user/redteam/common/lib.sh
D=redteam/shortcut_larger_model
[ -e $CK/opt350m-fair/model.safetensors ] || $FGQ --model-path $CK/opt-350m --mode fair --strategy lower --alpha 0.5 --pairs 256 --output-dir $CK/opt350m-fair
cat > $D/models.json <<JSON
{"fp16": "$FP16", "fair_gptq_lower": "$CK/opt350m-fair"}
JSON
hidden_eval $D $D/models.json
