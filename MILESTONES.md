# Reproduction Milestones

**Current: none**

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

## Stop Justification
- Not stopped. Import-path fix is being submitted in a second GPU smoke job.
