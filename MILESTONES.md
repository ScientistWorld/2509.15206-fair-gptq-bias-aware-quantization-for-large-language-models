# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-13 03:17] - method_runs
- Continuation audit found the previous Fair-GPTQ jobs ran end-to-end, but the implementation grouped quantization scales down output columns instead of across consecutive input columns.
- Corrected the quantizer to use row-wise scales over input-column groups and masked padding tokens during calibration Hessian collection.
- Submitting a new compute job to regenerate GPTQ-SS and Fair-GPTQ scores with the corrected method before reclaiming `core_claim`.
