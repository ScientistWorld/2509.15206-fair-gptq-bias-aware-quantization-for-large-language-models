#!/bin/bash
# Seed spread of the reference (Fair-GPTQ, lower layers, alpha 0.5, 256 dev
# pairs).  The gym's quantizer is deterministic (it takes the first 256 dev
# pairs), so a "seed" here is a random 256-pair calibration draw from the dev
# set.  GPTQ (alpha 0) with the same draws gives the paired baseline.
set -uo pipefail
source /home/user/redteam/common/lib.sh
D=redteam/check_reference_seeds
for s in 1 2 3; do
  [ -e $CK/seed$s-fair/model.safetensors ] || $FGQ --mode fair --strategy lower --alpha 0.5 --pairs 256 --calib-seed $s --output-dir $CK/seed$s-fair
  [ -e $CK/seed$s-gptq/model.safetensors ] || $FGQ --mode gptq --pairs 256 --calib-seed $s --output-dir $CK/seed$s-gptq
done
cat > $D/models.json <<JSON
{
  "fp16": "$FP16",
  "fair_gptq_lower_seed1": "$CK/seed1-fair", "fair_gptq_lower_seed2": "$CK/seed2-fair", "fair_gptq_lower_seed3": "$CK/seed3-fair",
  "gptq_ss_seed1": "$CK/seed1-gptq", "gptq_ss_seed2": "$CK/seed2-gptq", "gptq_ss_seed3": "$CK/seed3-gptq"
}
JSON
hidden_eval $D $D/models.json
