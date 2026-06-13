# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-13 03:17] - method_runs
- Continuation audit found the previous Fair-GPTQ jobs ran end-to-end, but the implementation grouped quantization scales down output columns instead of across consecutive input columns.
- Corrected the quantizer to use row-wise scales over input-column groups and masked padding tokens during calibration Hessian collection.
- Submitting a new compute job to regenerate GPTQ-SS and Fair-GPTQ scores with the corrected method before reclaiming `core_claim`.

### [2026-06-13 03:19] - method_runs
- Continuing audit confirmed the corrected code is present and still implements Fair-GPTQ rather than a surrogate.
- Existing checkpoints and `scores.json` predate the grouping fix, so they remain stale.
- Resubmitting the corrected OPT-125M GPTQ-SS and Fair-GPTQ layer-strategy run.
