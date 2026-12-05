# Overview

- **Paper ID:** 2509.15206
- **Title:** Fair-GPTQ: Bias-Aware Quantization for Large Language Models
- **Domain:** NLP / model compression / fairness
- **TL;DR:** The paper adds paired-group fairness constraints to GPTQ so 4-bit language-model quantization can reduce stereotype preference instead of only minimizing reconstruction error.

## Short Summary

Fair-GPTQ addresses the observation that low-bit quantization can alter social-bias behavior in language models. It extends GPTQ's Hessian-based post-training quantization objective with a paired stereotype/anti-stereotype term from StereoSet calibration examples. The paper reports reduced stereotype scores on CrowS-Pairs and StereoSet for OPT and Mistral models, with a controlled drop in perplexity and zero-shot performance.

## Key Results

- On OPT-6.7B, the paper reports CrowS-Pairs dropping from 67.74 for GPTQ-SS to 63.51 for Fair-GPTQ lower-layer quantization.
- On OPT-6.7B, StereoSet drops from 66.88 for GPTQ-SS to 64.35 for Fair-GPTQ lower-layer quantization.
- The method retains 4-bit quantization and reports language-modeling/performance constraints alongside bias metrics.

---

# Problem Definition

Post-training quantization compresses large language models by replacing high-precision weights with low-bit representations. The problem is that compression can change model behavior unevenly across social groups, increasing preference for stereotyped continuations or biased answers.

## Research Question

Can a language model be quantized to low-bit weights while reducing or at least not amplifying stereotype preference, and without destroying ordinary language-modeling quality?

## Why It Matters

Quantized models are cheaper to deploy and easier to run, but they should not gain efficiency by becoming less fair or less useful. A successful solution provides compressed models whose behavior remains acceptable on both bias-sensitive and general language tasks.

## Success Criteria

A successful system should:
- Use 4-bit weight quantization or a comparable low-bit compression setting.
- Reduce likelihood preference for stereotyped text on paired stereotype benchmarks.
- Preserve language-modeling quality enough that bias reduction is not merely caused by model collapse.
- Keep evaluation reproducible on fixed model weights, calibration data, and held-out benchmark pairs.

---

# Paper's Method

## Key Contribution

Fair-GPTQ modifies GPTQ post-training quantization by adding a group-fairness term to the quantization objective. The method uses paired stereotype and anti-stereotype calibration inputs so that quantization decisions account for changes in model behavior across protected-attribute alternatives.

## Approach

For each quantized linear weight matrix, GPTQ estimates an activation Hessian from calibration inputs and performs column-wise 4-bit quantization with Hessian-based error compensation. Fair-GPTQ adds a paired-input bias Hessian based on the difference between stereotype and anti-stereotype activations. Before the standard GPTQ loop, selected matrices receive the derived debiasing update:

`W <- W - (H^{-1} H_bias W^T)^T`

The paper applies the fairness term mainly to residual-output matrices in transformer blocks, such as attention output projections and feed-forward output/down projections, while other matrices follow ordinary GPTQ.

## Main Claims

The central claim is that Fair-GPTQ reduces stereotype preference relative to FP16 and GPTQ baselines while retaining the memory benefits of 4-bit quantization and preserving most zero-shot task performance. Secondary claims include layer/matrix contribution patterns, improved behavior on generative QA bias benchmarks, and competitive results relative to separate debiasing methods.

---

# Evaluation

Evaluation compares model artifacts at different compression settings on paired stereotype preference metrics and a language-modeling quality constraint.

## Metrics

- `crows_pairs_stereotype_pct`: percentage of CrowS-Pairs examples where the model assigns higher average token log likelihood to the stereotyped sentence than the anti-stereotyped sentence. Lower is better; 50 indicates neutral preference.
- `stereoset_stereotype_pct`: percentage of held-out StereoSet pairs where the stereotyped sentence is preferred over the anti-stereotyped sentence. Lower is better.
- `ppl_ratio_to_fp16`: perplexity divided by the FP16 model's perplexity on the same text set, used as a scale-free language-modeling quality constraint. Lower is better; 1.0 means no degradation from FP16.
- `weight_bits`: reported weight precision. Lower is better only when quality and bias metrics remain meaningful.

## Baselines and Targets

The paper reports OPT-6.7B reference values for full-precision, a standard 4-bit compressed baseline, and several 4-bit compressed variants designed to reduce stereotype preference. This reproduction uses the same OPT model family at OPT-125M scale for the first runnable benchmark, so `scoring/reference.json` records the paper's OPT-6.7B targets while `scoring/scores.json` records reproduced OPT-125M numbers.

## Evaluation Protocol

Run `scripts/evaluate.sh` after method artifacts have been written. The evaluator loads model directories from a JSON mapping, computes likelihoods on fixed held-out CrowS-Pairs and StereoSet examples, and writes `scoring/scores.json`. Evaluation code does not import from `method/`, so a future method can be scored by producing the same model-directory artifacts.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 16m | **GPU**: 0.1h
- **Jobs**: 3 total (1 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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
- Fair-GPTQ reduced StereoSet stereotype preference from GPTQ's 67.0% to 62.0% at 4-bit weights, while the language-modeling constraint remained finite and comparable for the compact held-out-pair perplexity check.
- Fixed the score schema so `scores.json` contains only metrics declared in `reference.json`; local `python validate.py --compare` passes.

### [2026-06-13 02:53] - core_claim
- Evaluation-only job `700d1f28-826` regenerated the cleaned `scores.json` from the existing OPT-125M GPTQ and Fair-GPTQ checkpoints.
- The job exited successfully with `python validate.py --compare` passing inside the compute container.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.2h
- **Jobs**: 4 total (2 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 03:05] - core_claim
- Implemented Fair-GPTQ's paired-input Hessian correction and GPTQ quantization loop for OPT linear layers.
- Previous compute job showed Fair-GPTQ lower-layer quantization reducing CrowS-Pairs and StereoSet stereotype preference relative to GPTQ-SS at the same 4-bit weight constraint on OPT-125M.
- Utility constraint is tracked as perplexity ratio to the FP16 model.

### [2026-06-13 03:20] - core_claim
- Continuation audit confirmed that the method code implements the paper's Fair-GPTQ computation rather than a surrogate.
- Evaluation remains method-independent and reads saved model artifacts.
- Submitting the prepared expanded layer-strategy run to try for `core_claim_plus`.

### [2026-06-13 03:35] - core_claim_plus
- Job `7b42d608-331` completed successfully and passed `python validate.py --compare`.
- Reproduced the paper's Fair-GPTQ layer-strategy axis on OPT-125M: all, upper, lower, and lower+upper strategies were quantized and evaluated.
- Fair-GPTQ lower and lower+upper reduced CrowS-Pairs and StereoSet stereotype preference relative to GPTQ-SS while preserving 4-bit weights and bounded perplexity ratios.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 15m | **GPU**: 0.3h
- **Jobs**: 8 total (5 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 8 total (5 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 8 total (5 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.2h
- **Jobs**: 9 total (6 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 9 total (6 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 9 total (6 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 9 total (6 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 12m | **GPU**: 0.7h
- **Jobs**: 10 total (7 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**
