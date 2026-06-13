# Reproduction Milestones

**Current: core_claim**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-06-13 02:35] - none
- Read the Fair-GPTQ paper and identified the core algorithm: paired-input bias Hessian, Fair-GPTQ debiasing update, then GPTQ column-wise quantization.
- Cloned the authors' public Fair-GPTQ reference implementation.
- Implemented local OPT Fair-GPTQ/GPTQ quantization and independent likelihood evaluation scripts.
- Downloaded required datasets and OPT-125M model files for offline compute-node execution.

### [2026-06-13 02:43] - none
- First GPU smoke job built the container and installed dependencies successfully.
- Job failed before quantization because direct script execution did not put `/home/user` on Python's import path.
- Cleaned method/evaluation/reproduction scripts and added `PYTHONPATH=/home/user` so tracked `data/` utilities import inside the container.

### [2026-06-13 02:50] - core_claim
- Second GPU smoke job executed OPT-125M GPTQ-SS and Fair-GPTQ lower-layer quantization end-to-end.
- Fair-GPTQ reduced CrowS stereotype preference from GPTQ's 58.0% to 52.0% at 4-bit weights on the 100-example smoke evaluation.
- Fair-GPTQ reduced StereoSet stereotype preference from GPTQ's 67.0% to 62.0% at 4-bit weights, while the language-modeling quality ratio remained comparable for the compact held-out-pair perplexity check.
- Fixed the score schema so `scores.json` contains only metrics declared in `reference.json`; local `python validate.py --compare` passes.

### [2026-06-13 02:53] - core_claim
- Evaluation-only job `700d1f28-826` regenerated the cleaned `scores.json` from the existing OPT-125M GPTQ and Fair-GPTQ checkpoints.
- The job exited successfully with `python validate.py --compare` passing inside the compute container.

### [2026-06-13 02:57] - core_claim
- Replaced the absolute held-out-pair perplexity score with `ppl_ratio_to_fp16`.
- This fixes the invalid comparison between paper WikiText-2 perplexity and the reproduction's compact StereoSet-pair perplexity proxy while retaining the paper's utility-degradation constraint.

## Stop Justification
- Stopping at `core_claim`: the actual Fair-GPTQ algorithm runs end-to-end at reduced OPT scale, produces reusable scored artifacts, and demonstrates reduced stereotype preference relative to GPTQ at the same 4-bit weight constraint. Higher milestones would require broader model/dataset scaling beyond the compact smoke reproduction.
