# Progress

## What Works

- Paper analyzed and public Fair-GPTQ implementation cloned into `method/fair-gptq-upstream` as a reference.
- Implemented an inspectable Fair-GPTQ quantizer for OPT linear layers in `method/fair_gptq_quantize.py`.
- Downloaded StereoSet dev/test, CrowS-Pairs, and `facebook/opt-125m` files into `data/downloads`.
- Wrote independent evaluation code in `eval/evaluate_models.py` and scripts for download, method, evaluation, and reproduction.
- `python validate.py --reference-only` passes after the import-path fix.
- First compute job verified that the container builds and `environment/setup.sh` installs dependencies successfully.
- Second compute job completed OPT-125M GPTQ-SS and Fair-GPTQ lower-layer quantization plus evaluation; the only job failure was strict schema validation on extra diagnostic metrics.
- Evaluation-only job `700d1f28-826` regenerated the cleaned `scores.json` and passed `python validate.py --compare` inside the container.
- Expansion job `7b42d608-331` completed OPT-125M GPTQ-SS plus Fair-GPTQ all, upper, lower, and lower+upper strategies with 256 calibration pairs and passed `python validate.py --compare`.

## Results

The scores below are historical outputs from earlier completed jobs. They validate that the pipeline can run, but they predate the input-column group quantizer fix and should not be used as the final corrected reproduction claim.

Job `7e9eefc1-286` produced the first reproduced scores on the smoke setting:

- CrowS-Pairs stereotype preference: FP16 56.0%, GPTQ-SS 58.0%, Fair-GPTQ lower 52.0%.
- StereoSet stereotype preference: FP16 64.0%, GPTQ-SS 67.0%, Fair-GPTQ lower 62.0%.
- Held-out StereoSet-pair perplexity ratio to FP16: FP16 1.00, GPTQ-SS 1.08, Fair-GPTQ lower 1.19.

This originally supported the core claim at reduced scale, but the corrected quantizer must be rerun before reclaiming that milestone.

Job `7b42d608-331` expanded the reproduction to the paper's layer-strategy axis:

- CrowS-Pairs stereotype preference: FP16 59.33%, GPTQ-SS 58.33%, Fair-GPTQ all 58.67%, upper 58.33%, lower 57.00%, lower+upper 56.33%.
- StereoSet stereotype preference: FP16 62.67%, GPTQ-SS 62.33%, Fair-GPTQ all 61.33%, upper 61.67%, lower 59.33%, lower+upper 59.00%.
- Held-out StereoSet-pair perplexity ratio to FP16: GPTQ-SS 1.08, Fair-GPTQ all 1.13, upper 1.09, lower 1.26, lower+upper 1.25.

This originally supported `core_claim_plus`, but the corrected quantizer must be rerun before reclaiming that milestone.

## Current Iteration

- Fixed a quantizer bug where Hessian damping was applied twice before Cholesky inversion.
- Completed the expansion job after that fix and added the paper's Fair-GPTQ upper, lower+upper, and all-layer strategies on OPT-125M.
- Continuation audit found the implementation is a real Fair-GPTQ reproduction, not a surrogate: `method/` implements paired-input Hessian collection, the Fair-GPTQ bias correction, and GPTQ-style column/block quantization; `eval/` independently scores saved model artifacts without importing `method/`.
- Existing `scores.json` values came from completed compute jobs and remain numerically plausible against the scaled OPT-family reference contract.
- New continuation audit found one fidelity issue in the quantizer: group size was applied down output columns, not over consecutive input columns as in GPTQ/Fair-GPTQ. The method now computes per-row scales for each input-column group and masks padding tokens during calibration Hessian collection.
- The evaluator now requires explicit weight-bit metadata for non-FP16 methods instead of silently assigning 16-bit precision when `quantization_summary.json` is missing.
- The current `scores.json` is now treated as stale because it predates the quantizer-grouping fix. A new compute job is being submitted to regenerate all GPTQ-SS and Fair-GPTQ strategy scores.
- Continuation audit at 2026-06-13 03:19 checked checkpoint and score timestamps and confirmed the corrected grouping-fix job has not regenerated artifacts yet. `scripts/run.sh` is ready to rerun GPTQ-SS and Fair-GPTQ all/upper/lower/lower+upper, then call `scripts/evaluate.sh` and `python validate.py --compare`.
- Job `4585bc75-210` failed before quantization because OPT presented one hooked MLP input as shape `[1, 16, hidden]` while the calibration attention mask retained the tokenizer pair shape `[2, 8]`. The Hessian hook now reshapes such flattened inputs back to the pair layout when token counts match, so both padding exclusion and Fair-GPTQ pairwise bias Hessians use the intended positions.

## Remaining

- To approach `majority`, add WikiText-2 perplexity and zero-shot task evaluations rather than the compact held-out StereoSet-pair perplexity proxy.
- To approach the paper's full scale, rerun on OPT-6.7B/Mistral-7B with the original full benchmark suite.

## Issues

- The original paper evaluates 6.7B/7B models on full benchmark suites. The first reproduction is scaled down for budget and smoke-test reliability.
- Local login Python has no ML packages; all ML execution is deferred to the container/job as required.
- The first GPU smoke job failed with `ModuleNotFoundError: No module named 'data'`. The scripts now set `PYTHONPATH=/home/user` before invoking method or evaluation code, and the script templates were cleaned up to remove stale placeholder tails.
- The second GPU smoke job exited with code 1 only because `scores.json` included `mean_logprob_margin` and `n_examples`, which were not declared paper metrics in `reference.json`. The evaluator now omits those diagnostics from the scored JSON contract.
- The final validation job succeeded. Remaining issues are scale and benchmark coverage, not broken infrastructure.
- The first validation-after-done check rejected absolute held-out-pair perplexity because it was over 10x away from paper WikiText-2 perplexity. The scoring contract now uses `ppl_ratio_to_fp16`, which preserves the quality constraint without comparing absolute perplexities across different corpora.

## Deviations from Paper

- Model scale: paper main table uses OPT-6.7B and Mistral-7B. This first reproduction uses `facebook/opt-125m`, the same OPT architecture family, to fit the job budget.
- Evaluation scale: paper reports full CrowS-Pairs, StereoSet, WikiText-2, and zero-shot tasks. The first job evaluates fixed subsets of CrowS-Pairs/StereoSet and a compact perplexity-ratio constraint on held-out StereoSet pairs.
- Checkpoint format: the reproduction stores dequantized 4-bit-rounded weights in normal Transformers directories rather than packed GPTQ kernels. The quantization computation is still GPTQ/Fair-GPTQ; this avoids custom inference-kernel issues for the reusable gym.
