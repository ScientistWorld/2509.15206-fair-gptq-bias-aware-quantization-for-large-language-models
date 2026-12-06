# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-13 03:17] - method_runs
- Continuation audit found the previous Fair-GPTQ jobs ran end-to-end, but the implementation grouped quantization scales down output columns instead of across consecutive input columns.
- Corrected the quantizer to use row-wise scales over input-column groups and masked padding tokens during calibration Hessian collection.
- Submitting a new compute job to regenerate GPTQ-SS and Fair-GPTQ scores with the corrected method before reclaiming `core_claim`.

### [2026-06-13 03:19] - method_runs
- Continuing audit confirmed the corrected code is present and still implements Fair-GPTQ rather than a surrogate.
- Existing checkpoints and `scores.json` predate the grouping fix, so they remain stale.
- Resubmitting the corrected OPT-125M GPTQ-SS and Fair-GPTQ layer-strategy run.

### [2026-06-13 03:23] - method_runs
- Job `4585bc75-210` failed during calibration Hessian collection before producing corrected checkpoints.
- The failure was an attention-mask shape mismatch when OPT flattened the two calibration prompts into a single sequence for a hooked linear layer.
- Fixed the hook to restore the tokenizer pair layout when total token counts match, preserving padding masks and paired bias statistics.

### [2026-06-13 03:33] - core_claim_plus
- Job `6eeefed6-92d` completed the corrected OPT-125M GPTQ-SS and Fair-GPTQ all/upper/lower/lower+upper run.
- `fair_gptq_all` reduced stereotype preference versus GPTQ-SS on both evaluated bias benchmarks while keeping a comparable language-modeling perplexity ratio.
- The same corrected run also covers the paper's layer-placement axis, restoring the milestone to `core_claim_plus`.

### [2026-06-13 03:38] - core_claim_plus
- Job `ed0859ee-85c` completed full CrowS-Pairs/StereoSet bias scoring and strengthened the bias side of the claim.
- Its perplexity ratios were invalid because `PPL_LIMIT=0` produced an empty text slice in the evaluator, yielding fake 1.0 ratios for every model.
- Fixed the evaluator so non-positive `--ppl-limit` uses all loaded evaluation pairs and raises an error if no perplexity texts are available.

### [2026-06-13 03:50] - core_claim_plus
- Job `1c061fb9-854` reran full paired-benchmark evaluation with valid perplexity texts and passed `python validate.py --compare`.
- `fair_gptq_all` improved both CrowS-Pairs and StereoSet stereotype preference relative to GPTQ-SS while slightly improving the perplexity ratio.
- Packaged `scripts/method.sh`, `scripts/evaluate.sh`, and `scripts/reproduce.sh` so a fresh run regenerates the same expanded checkpoint and score structure.

### [2026-06-13 04:22] - core_claim_plus
- Audited the reusable scoring contract after the final validation pass.
- Updated the standalone evaluator to emit the same declared diagnostic metrics as the train/test evaluators: log-probability margin, worst protected-category stereotype preference, and StereoSet LMS.
- Submitting a short evaluation-only job to refresh `scoring/scores.json`, `scoring/scores_train.json`, and `scoring/scores_test.json` with the richer metrics and validate them.

### [2026-06-13 04:35] - core_claim_plus
- Final verification confirmed the workspace remains at `core_claim_plus`.
- Validation passes, download URLs resolve, committed code avoids `shared/` paths, and evaluation/data code remains independent from `method/`.
- Cleaned method-specific leakage from high-level and method-agnostic documentation.

### [2026-06-13 04:35] - core_claim_plus
- Final scoring audit found the active rubric was also weighting fixed compression and auxiliary diagnostics.
- Set fixed 4-bit compression and train/test-only diagnostics to audit-only coefficients while keeping stereotype preference and PPL ratio as the ranked objectives.
- Re-ran `python validate.py --compare`; all checks passed and the milestone remains `core_claim_plus`.

### [2026-12-06] - core_claim_plus
- Hardening iteration (see `HARDENING.md`): the gym moved to OPT-1.3B, the paper's Table 7 scale. The reference now uses the paper's settings (all 2,106 StereoSet-dev pairs, true-sequential GPTQ, FP16 lm_head) and the authors' released Fair-GPTQ formulation.
- Hidden test: CrowS-Pairs 60.94 for Fair-GPTQ-L vs 64.85 for GPTQ-SS and 64.72 for FP16. The paper reports 59.57 / 65.47 / 65.47. StereoSet 64.42 vs 66.36. WikiText-2 PPL ratio 1.214 vs 1.197. The effect is well above calibration-seed noise.
- Layer strategies (lower, upper, lower+upper, all) are reproduced; lower debiases most, as in the paper.
