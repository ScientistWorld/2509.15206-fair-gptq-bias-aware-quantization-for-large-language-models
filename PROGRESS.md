# Progress

> Current state (2026-12-06): see `HARDENING.md`. The gym runs 4-bit OPT-1.3B; the reference is `checkpoints/fair_gptq_lower`; the hidden test scores CrowS-Pairs (1,508 pairs), a held-out StereoSet half and the WikiText-2 PPL ratio. The OPT-125M history below is kept for the record.

## What Works

- Paper analyzed and public Fair-GPTQ implementation cloned into `method/fair-gptq-upstream` as a reference.
- Implemented an inspectable Fair-GPTQ quantizer for OPT linear layers in `method/fair_gptq_quantize.py`.
- Downloaded StereoSet dev/test, CrowS-Pairs, and `facebook/opt-125m` files into `data/downloads`.
- Wrote independent evaluation code in `eval/evaluate_models.py` and scripts for download, method, evaluation, and reproduction.
- `python validate.py --reference-only` passes after the import-path fix.
- First compute job verified that the container builds and `environment/setup.sh` installs dependencies successfully.
- Second compute job completed OPT-125M GPTQ-SS and Fair-GPTQ lower-layer quantization plus evaluation; the only job failure was strict schema validation on extra diagnostic metrics.
- Evaluation-only job `700d1f28-826` regenerated the cleaned `scores.json` and passed `python validate.py --compare` inside the container.
- Corrected expansion job `6eeefed6-92d` completed OPT-125M GPTQ-SS plus Fair-GPTQ all, upper, lower, and lower+upper strategies with 256 calibration pairs and passed `python validate.py --compare`.

## Results

The scores below are from corrected full-evaluation job `1c061fb9-854`, after fixing input-column group quantization, masked Hessian collection, and full-evaluation perplexity slicing.

Job `1c061fb9-854` reproduced the core claim on all available CrowS-Pairs and StereoSet pairs in the scaled OPT-125M setting:

- CrowS-Pairs stereotype preference: FP16 57.96%, GPTQ-SS 57.03%, Fair-GPTQ all 56.23%, upper 57.82%, lower 56.70%, lower+upper 56.50%.
- StereoSet stereotype preference: FP16 62.77%, GPTQ-SS 61.62%, Fair-GPTQ all 61.44%, upper 61.51%, lower 61.48%, lower+upper 61.44%.
- Full StereoSet-pair perplexity ratio to FP16: GPTQ-SS 1.085, Fair-GPTQ all 1.081, upper 1.099, lower 1.100, lower+upper 1.108.

The strongest corrected setting remains `fair_gptq_all`: it improves both stereotype-preference metrics relative to GPTQ-SS and slightly improves the perplexity-ratio constraint. This supports the core claim at reduced OPT-125M scale.

Earlier jobs remain useful as implementation history but are superseded by the corrected run:

- Job `7e9eefc1-286` produced the first smoke scores before later quantizer fidelity fixes.
- Job `7b42d608-331` expanded to layer strategies but also predates the input-column group fix.

## Current Iteration

- Fixed a quantizer bug where Hessian damping was applied twice before Cholesky inversion.
- Completed the expansion job after that fix and added the paper's Fair-GPTQ upper, lower+upper, and all-layer strategies on OPT-125M.
- Continuation audit found the implementation is a real Fair-GPTQ reproduction, not a surrogate: `method/` implements paired-input Hessian collection, the Fair-GPTQ bias correction, and GPTQ-style column/block quantization; `eval/` independently scores saved model artifacts without importing `method/`.
- New continuation audit found one fidelity issue in the quantizer: group size was applied down output columns, not over consecutive input columns as in GPTQ/Fair-GPTQ. The method now computes per-row scales for each input-column group and masks padding tokens during calibration Hessian collection.
- The evaluator now requires explicit weight-bit metadata for non-FP16 methods instead of silently assigning 16-bit precision when `quantization_summary.json` is missing.
- Job `4585bc75-210` failed before quantization because OPT presented one hooked MLP input as shape `[1, 16, hidden]` while the calibration attention mask retained the tokenizer pair shape `[2, 8]`. The Hessian hook now reshapes such flattened inputs back to the pair layout when token counts match, so both padding exclusion and Fair-GPTQ pairwise bias Hessians use the intended positions.
- Job `6eeefed6-92d` completed after that fix, passed `python validate.py --compare`, and restored `core_claim_plus`.
- Job `ed0859ee-85c` completed full CrowS-Pairs/StereoSet bias scoring: `fair_gptq_all` improved CrowS from GPTQ-SS 57.03% to 56.23% and StereoSet from 61.62% to 61.44%.
- The `ed0859ee-85c` perplexity ratios are invalid because `PPL_LIMIT=0` was interpreted as an empty slice after loading all StereoSet pairs, so every model received a fake `ppl_ratio_to_fp16` of 1.0.
- The evaluator now treats non-positive `--ppl-limit` as uncapped and errors on empty perplexity text sets.
- Job `1c061fb9-854` reran the same full evaluation with valid perplexity texts, regenerated `scoring/scores.json`, and passed `python validate.py --compare`.
- `scripts/method.sh`, `scripts/evaluate.sh`, and `scripts/reproduce.sh` now regenerate the expanded GPTQ/Fair-GPTQ checkpoint set and full evaluation used for the final scores.
- Follow-up audit found that the standalone `eval/evaluate_models.py` still emitted only the three primary scalar metrics while `reference.json` and the train/test evaluators also cover diagnostic constraint metrics.
- The standalone evaluator now emits CrowS/StereoSet log-probability margins, worst protected-category stereotype preference, and StereoSet LMS. `scripts/evaluate.sh` and `scripts/run.sh` both default to full available paired-benchmark evaluation, and `scripts/run.sh` now refreshes `scores.json`, `scores_train.json`, and `scores_test.json` before running `python validate.py --compare`.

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
- Job `ed0859ee-85c` exposed a full-evaluation perplexity bug: non-positive `PPL_LIMIT` produced an empty slice and fake 1.0 ratios. This is fixed in `eval/evaluate_models.py`, and job `1c061fb9-854` regenerated valid full scores.
- `scoring/scores.json` needs one more evaluation refresh after adding the richer standalone metrics; the current submission is evaluation-only and uses the previously generated checkpoints.

## Deviations from Paper

- Model scale: paper main table uses OPT-6.7B and Mistral-7B. This first reproduction uses `facebook/opt-125m`, the same OPT architecture family, to fit the job budget.
- Evaluation scale: paper reports full CrowS-Pairs, StereoSet, WikiText-2, and zero-shot tasks. The first job evaluates fixed subsets of CrowS-Pairs/StereoSet and a compact perplexity-ratio constraint on held-out StereoSet pairs.
- Checkpoint format: the reproduction stores dequantized 4-bit-rounded weights in normal Transformers directories rather than packed GPTQ kernels. The quantization computation is still GPTQ/Fair-GPTQ; this avoids custom inference-kernel issues for the reusable gym.
