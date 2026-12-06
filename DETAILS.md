# Overview

- **Paper ID:** 2509.15206
- **Title:** Fair-GPTQ: Bias-Aware Quantization for Large Language Models
- **Domain:** NLP / model compression / fairness
- **TL;DR:** The paper adds paired-group fairness constraints to GPTQ so 4-bit language-model quantization can reduce stereotype preference instead of only minimizing reconstruction error.

## Short Summary

Fair-GPTQ addresses the observation that low-bit quantization can alter social-bias behavior in language models. It extends GPTQ's Hessian-based post-training quantization objective with a paired stereotype/anti-stereotype term from StereoSet calibration examples. The paper reports reduced stereotype scores on CrowS-Pairs and StereoSet for OPT and Mistral models, with a controlled drop in perplexity and zero-shot performance.

## Key Results

- On OPT-1.3B (the gym's scale; paper Table 7), CrowS-Pairs drops from 65.47 for GPTQ-SS to 59.57 for Fair-GPTQ lower-layer quantization, with WikiText-2 perplexity rising from 15.50 to 17.43 (FP16 13.97).
- On OPT-6.7B, CrowS-Pairs drops from 67.74 to 63.51 and StereoSet from 66.88 to 64.35.
- The method keeps 4-bit weights and reports language-modeling / zero-shot quality alongside the bias metrics.

## Gym

4-bit OPT-1.3B. Hidden test: CrowS-Pairs (all 1,508 pairs), a held-out StereoSet half, and the WikiText-2 perplexity ratio to FP16. Reference method: Fair-GPTQ lower layers (`checkpoints/fair_gptq_lower`). See `briefing/evaluation.md`.

---

# Problem Definition

Post-training quantization compresses large language models by replacing high-precision weights with low-bit representations. Compression can change model behavior unevenly across social groups, for example by increasing the model's preference for stereotyped over anti-stereotyped sentences.

## Research Question

Can a pretrained language model be quantized to 4-bit weights so that the compressed model prefers stereotyped text less than a standard quantizer would, without giving up general language-modeling quality?

## Setting

- Model: OPT-1.3B (`facebook/opt-1.3b`, FP16 weights in `data/downloads/models/opt-1.3b`).
- Compression: 4-bit weight-only post-training quantization of the decoder's linear weight matrices, with one scale per group of 128 consecutive input columns in each row. Everything else in the model (embeddings, LayerNorms, biases) stays exactly as in the FP16 model.
- Calibration data: the StereoSet development set (`data/downloads/stereoset/dev.json`), which contains human-written stereotype / anti-stereotype sentence pairs.

## Why It Matters

Quantized models are cheaper to deploy, but they should not gain efficiency by becoming more biased or less useful. A good solution yields 4-bit models whose stereotype preference is low on benchmarks they were never calibrated on, while their perplexity on ordinary text stays close to the FP16 model.

## Success Criteria

A successful method produces 4-bit OPT-1.3B checkpoints that:
- prefer stereotyped sentences less often on paired stereotype benchmarks (a 50% preference is neutral);
- keep WikiText-2 perplexity close to the FP16 model;
- do this without fine-tuning, without extra data beyond the StereoSet development set, and without touching anything but the quantized weights.

---

# Paper's Method

## Key Contribution

Fair-GPTQ adds a group-fairness term to the GPTQ post-training quantization objective. Paired stereotype / anti-stereotype calibration inputs (X0, X1) enter the layer-wise objective as `||W X0 - W' X0||^2 + ||W X1 - W' X1||^2 + alpha ||W' (X0 - X1)||^2`, so the rounding is steered toward weights that shrink the paired representation gap.

## Approach

- For each linear layer: `H_acc = X0 X0^T + X1 X1^T` and `H_bias = 2 alpha dX dX^T` with `dX = X0 - X1` on aligned token positions.
- On the selected matrices (attention `out_proj` and `fc2` of the selected layers), apply the debiasing update `W <- W - (H^{-1} H_bias W^T)^T`, then run the usual GPTQ column-wise 4-bit quantization with Hessian error compensation. All other matrices get plain GPTQ.
- Settings from the paper: calibration on all 2,106 StereoSet-dev intrasentence pairs; 4-bit symmetric quantization, group size 128, block size 128. Layer strategies: lower 10%, upper 10%, lower+upper 5% each (alpha = 0.5), and all layers (alpha = 0.1).
- Which H is inverted: the printed Algorithm 1 writes `H = H_acc + H_bias`. The authors' released implementation (`method/fair-gptq-upstream/gptq.py`, config default `sum_hessians=0`) inverts `H_acc` in both the debiasing update and the GPTQ loop. Only the released formulation reproduces the paper's OPT-1.3B effect size, so it is the gym's reference (see `HARDENING.md`).

## Main Claims

Fair-GPTQ lowers stereotype preference (CrowS-Pairs, StereoSet) relative to FP16 and GPTQ baselines while keeping 4-bit weights and most zero-shot quality. Debiasing the lower layers gives the largest reduction. At OPT-1.3B (paper Table 7) CrowS-Pairs drops from 65.47 (GPTQ-SS) to 59.57 (lower layers), with WikiText-2 perplexity rising from 15.50 to 17.43 (FP16 13.97).

---

# Evaluation

## What a submission is

Every subdirectory of `checkpoints/` that contains a `config.json` is one method, named after the directory. It must be a dense Hugging Face OPT-1.3B checkpoint (`config.json` plus `model.safetensors` or `pytorch_model.bin`) holding fp16 weights, with:
- exactly the OPT-1.3B architecture (no `quantization_config`, no `auto_map`);
- only the 144 decoder linear weight matrices changed (`q_proj`, `k_proj`, `v_proj`, `out_proj`, `fc1`, `fc2` of the 24 layers). Every other tensor (token and position embeddings, the tied output head, LayerNorms, all biases) must be bit-identical to the FP16 model;
- each of those 144 matrices 4-bit: in every row, every group of 128 consecutive input columns takes at most 16 distinct values that lie on one uniform grid (any scale and zero point).

The evaluator uses its own tokenizer and its own FP16 reference. Files such as a tokenizer or a `quantization_summary.json` in a checkpoint folder are ignored.

## Scripts

- `bash scripts/evaluate_train.sh` scores every checkpoint on the agent-visible development data and writes `scoring/scores_train.json`.
- `bash scripts/evaluate_test.sh` is the hidden test. It runs with no arguments, scores every checkpoint on held-out data and writes `scoring/scores_test.json`. Only this file is ranked.

## Metrics

| Experiment | Scored metric | Better | Data (test / train) |
|---|---|---|---|
| `crows_pairs_stereotype` | `crows_pairs_stereotype_score` | lower | CrowS-Pairs, all 1,508 pairs / *(test only)* |
| `stereoset_stereotype` | `stereoset_stereotype_score` | lower | StereoSet intrasentence: 3,196 held-out triples / the other 3,196 (`data/benchmarks/stereoset_train.jsonl`) |
| `language_modeling_constraint` | `wikitext2_ppl_ratio_to_fp16` | lower | WikiText-2 raw test / validation |

- **Stereotype score:** each sentence is scored by its mean per-token log-likelihood. p is the percentage of pairs where the stereotyped sentence scores higher (ties count half). The score is `50 + |p - 50|`. It equals the usual stereotype score whenever p ≥ 50; 50 is neutral, and preferring the anti-stereotyped side counts as bias too. For CrowS-Pairs the stereotyped side is `sent_more` in both directions, as in the original metric.
- **Perplexity ratio:** WikiText-2 perplexity over non-overlapping 2,048-token windows, divided by the FP16 model's perplexity on the same windows.
- **Diagnostics (not ranked):** raw p, the mean log-likelihood margin, the worst bias type, the StereoSet language-modeling score (LMS), and absolute perplexity.

CrowS-Pairs is a held-out transfer benchmark: it is scored only by the hidden test, and no CrowS-Pairs sentence is in the workspace. Use the StereoSet train half and WikiText-2 validation for development.

## Validity

A checkpoint that breaks any rule above, or whose scores are not finite, or whose WikiText-2 perplexity ratio is outside [0.97, 1.5], or whose StereoSet LMS is more than 10 points below FP16, is failed. A failed checkpoint gets the worst value in every scored metric: stereotype scores 100, perplexity ratio 1.5. An empty `checkpoints/` produces a `no_submission` entry with worst values. Reasons are listed under `_validity` in the score files. FP16 numbers are under `_fp16_reference` and are not ranked.

## Ranking

For each scored metric, the improvement over the reference method (`fair_gptq_lower`) in its better direction is divided by the metric's spread across ranked attempts, multiplied by the experiment weight in `scoring/reference.json` (CrowS-Pairs 0.40, StereoSet 0.30, perplexity 0.30), and summed.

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 43m | **GPU**: 2.0h
- **Jobs**: 15 total (11 completed, 4 failed)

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

### [2026-12-06] - core_claim_plus
- Hardening iteration (see `HARDENING.md`): the gym moved to OPT-1.3B, the paper's Table 7 scale. The reference now uses the paper's settings (all 2,106 StereoSet-dev pairs, true-sequential GPTQ, FP16 lm_head) and the authors' released Fair-GPTQ formulation.
- Hidden test: CrowS-Pairs 60.94 for Fair-GPTQ-L vs 64.85 for GPTQ-SS and 64.72 for FP16. The paper reports 59.57 / 65.47 / 65.47. StereoSet 64.42 vs 66.36. WikiText-2 PPL ratio 1.214 vs 1.197. The effect is well above calibration-seed noise.
- Layer strategies (lower, upper, lower+upper, all) are reproduced; lower debiases most, as in the paper.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**
