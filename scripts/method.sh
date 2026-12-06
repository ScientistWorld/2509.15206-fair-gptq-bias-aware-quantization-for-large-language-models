#!/bin/bash
# Fair-GPTQ on OPT-1.3B with the paper's settings: all 2,106 StereoSet-dev
# pairs, 4-bit, group 128, block 128, true-sequential GPTQ, lm_head in FP16.
# alpha = 0.5 for the grouped-layer strategies and 0.1 for ALL (Sec. 5.1).
# Debiasing update and GPTQ loop use H_acc^{-1}, as in the authors' released
# code (config default sum_hessians=0); see method/fair_gptq_quantize.py.
# Writes checkpoints/{gptq_ss, fair_gptq_lower, fair_gptq_upper,
# fair_gptq_lower_upper, fair_gptq_all}. The reference method is fair_gptq_lower.
set -euo pipefail

cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
mkdir -p checkpoints

bash scripts/baseline.sh

run() {
  local name="$1"; shift
  [ -e "checkpoints/${name}/model.safetensors" ] || \
    python method/fair_gptq_quantize.py --mode fair --output-dir "checkpoints/${name}" "$@"
}
run fair_gptq_lower       --strategy lower       --alpha 0.5
run fair_gptq_upper       --strategy upper       --alpha 0.5
run fair_gptq_lower_upper --strategy lower_upper --alpha 0.5
run fair_gptq_all         --strategy all         --alpha 0.1
