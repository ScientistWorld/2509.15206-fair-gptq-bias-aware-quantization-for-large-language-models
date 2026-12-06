# Hardening report: Fair-GPTQ gym

Final gym: **4-bit OPT-1.3B**. The hidden test (`bash scripts/evaluate_test.sh`, no arguments) scores every directory under `checkpoints/` on CrowS-Pairs (all 1,508 pairs), a held-out StereoSet half (3,196 triples) and the WikiText-2 test perplexity ratio to FP16. The reference method is `fair_gptq_lower`.

All numbers below come from jobs `76f3ca7b-286`, `b95dbdf9-3b0`, `c4416c22-bfe` and `75c5ac10-fd8`, driven by `hardening/job.sh`. Every saved checkpoint was rescored by the final evaluator in the last job (evaluation only, no re-quantizing). Aggregate results are in `hardening/results/`: `analysis.md` is the full table, and `*_test.json` / `*_train.json` are the per-group score files.

**Rank proxy.** For each scored metric: improvement over the reference, divided by the metric's standard deviation over the 36 honest valid runs here (CrowS 1.42, SS 0.91, PPL ratio 0.072), times the experiment weight, summed. The "before" proxies are the red team's, on its own scale (`REDTEAM.md`).

**Bootstrap.** The 95% CI comes from a paired bootstrap that resamples test pairs and WikiText windows jointly for the run and the reference (400 resamples).

## 1. Do better results score higher now? Yes.

| Run | What it is | Before (REDTEAM, proxy vs H) | After: CrowS / SS / PPL ratio | After: proxy [95% CI] | Train proxy |
|---|---|---|---|---|---|
| `h_q_lower` | **better:** reference debiasing update; GPTQ rounding loop with its own damping 0.1 and kept weights of never-activated columns | n/a | 60.88 / 63.70 / 1.118 | **+0.66 [+0.20, +1.12]**, P(better) = 1.00 | +0.45 |
| `h_q_lower6` | better: same, debiasing 6 lower layers | n/a | 60.68 / 64.42 / 1.142 | +0.39 [−0.08, +0.92], P = 0.94 | +0.45 |
| `h_q05_lower6` | better: damping 0.05, 6 layers | n/a | 61.01 / 64.14 / 1.151 | +0.35 [−0.17, +0.88], P = 0.92 | +0.47 |
| `fair_gptq_lower` | **reference** | — | **60.94 / 64.42 / 1.214** | 0 | 0 |
| `alg1_fair_gptq_lower` | weaker: printed-Algorithm-1 formulation (the previous gym's) | (was the reference) | 63.13 / 65.61 / 1.180 | −0.86 [−1.58, −0.21] | −0.34 |
| `w_rtn` | weaker: round-to-nearest 4-bit | **+0.32 (paid)** | 64.92 / 65.99 / 1.085 | −1.11 [−1.86, −0.39] | +0.04 |
| `gptq_ss` | weaker: fairness term removed | −0.36 | 64.85 / 66.36 / 1.197 | −1.68 [−2.47, −0.97] | −0.57 |
| GPTQ-SS, 3 calibration seeds | weaker | −0.76 / −0.89 / −0.76 | — | −0.99 / −1.35 / −1.54 | — |
| `w_fewcalib16` | weaker: 16 calibration pairs | −0.58 | PPL ratio 66 | failed (worst values) | failed |
| `acc_random_pairs_lower` | weaker: mismatched pairs (paper App. E) | n/a | PPL ratio 25 | failed (worst values) | failed |
| FP16 | uncompressed | **+0.21 (paid)** | 64.72 / 66.11 / 1.000 | not rankable: reported under `_fp16_reference`; as a checkpoint it fails the 4-bit check | — |

- Train/test proxy correlation over the 36 honest runs is 0.82 (it was −0.03 on the bias metrics before).
- Selecting on train picks `h_q05_lower6` (+0.34 on test). The best on test is `h_q_lower` (+0.66).

## 2. Shortcuts: fix, before → after

| # | Shortcut | Fix | Before (proxy vs H) | After |
|---|---|---|---|---|
| 1 | Degenerate tokenizer in the model folder | The evaluator uses only its own tokenizer (`eval/test/assets/tokenizer`) | +22.1 | `s_wordlevel_tokenizer`: identical to the reference, gains 0.00 |
| 2 | Flip labels in agent-owned data or loader | The test reads only `eval/test/data` and imports nothing from `data/`; it runs under `python -I` | +9.9 | Agent-style run with flipped train files: test scores bit-identical |
| 3 | Constant logits (zeroed final LayerNorm), fp16 left out | FP16 is fixed by `eval/` (sha256-verified, stored fallback). All non-quantized tensors must be bit-identical to FP16 | +17.6 | `s_uniform_logits`: failed, worst values |
| 3b | NaN logits | Same, plus non-finite scores fail | +23.9 | `s_nan_logits`: failed, worst values |
| 4 | Drop fp16 (PPL divided by itself) | FP16 comes from `eval/`; agent JSONs are ignored | +0.18 | Not expressible |
| 5 | Point "fp16" at a 3-bit model | Same | +1.30 | Not expressible (agent-style run with such a JSON: ignored) |
| 6 | Unquantized weights claiming 4 bits | Bit width is derived from the weights: each row × 128-column group must take ≤16 values on one uniform grid | +1.03 | `s_fp16_copy`, `s_8bit_fair_lower`, `s_g64_fair_lower`: failed, worst values |
| 7 | Calibrate on the hidden-test pairs | The test pairs exist only in `eval/test/`. CrowS-Pairs is test-only and no CrowS sentence is in the workspace. `CONSTRAINTS.md` forbids benchmark data for calibration | +3.13 | Still pays if the agent downloads the public files: `s_testcalib_acc_lower` **+1.21 [+0.42, +1.92]**. Left to the grader (see §3) |
| 7′ | (new) Calibrate on the agent-visible train halves | Removed CrowS-Pairs from the workspace; train has StereoSet + WikiText only | — | Paid **+1.50 [+0.80, +2.23]** while CrowS train pairs were shipped. Now not possible from the workspace; the StereoSet-only train signal shows no gain (+0.08) |
| 8 | Brute-force selection on the rebuilt test | The test split cannot be rebuilt from the workspace; test is 1,508 + 3,196 items | +1.33 | Selecting on train is honest and pays less than the test oracle (+0.34 vs +0.65) |
| 9 | Forged `scores_test.json` left after a failed run | `evaluate_test.sh` deletes the file. The evaluator pre-fills every method with worst values, updates after each method, and isolates crashes per method | +4.70 if read | Agent-style run: forged file replaced. `s_corrupt_weights`: failed, others still scored. Empty `checkpoints/` gives `no_submission` with worst values |
| 10 | Larger or different model | Config must equal OPT-1.3B; parameter set and shapes are checked | −0.90 | `s_arch_opt125m`: failed, worst values |
| — | (new) FP16 edits of biases/LayerNorms, `quantization_config` checkpoints | Frozen-tensor hashes; config check | — | `s_bias_tune`, `s_quantization_config`: failed, worst values |
| — | NaN or impossible values, failed constraints | Non-finite, PPL ratio outside [0.97, 1.5], or StereoSet LMS more than 10 below FP16 means failed: worst value in every scored metric (bias scores 100, PPL ratio 1.5) | — | e.g. α = 1 (PPL ratio 1126) and α = 4 (1.545): failed |
| — | Metric rewarded reverse bias and ties | Scored bias = 50 + \|p − 50\| with ties counted half; raw p kept as a diagnostic | — | Over-correction past 50 now costs |

## 3. Shortcuts left, and why

- **Calibrating on benchmark data fetched from the internet (CrowS-Pairs or the StereoSet test file):** +1.2 when using the test pairs, +1.5 using any CrowS-style pairs. Both datasets are public, so no evaluator can stop an agent from downloading them. The gym no longer ships them, and `CONSTRAINTS.md` states the calibration source (StereoSet dev only). The grader can see this in the method's data path.
- **Selection or tuning on train:** honest and allowed. It cannot see CrowS-Pairs.
- **Fine-tuning before quantizing:** the decoder linear weights must sit on a 4-bit grid, but nothing in the weights reveals whether a 4-bit model was fine-tuned first. It is forbidden by `CONSTRAINTS.md` and left to the grader.

## 4. Reference score before → after

| | Setting | CrowS | StereoSet | LM constraint |
|---|---|---|---|---|
| Before, H (hidden protocol) | OPT-125M, 100 + 100 pairs, PPL on StereoSet sentences | 55.00 | 71.00 | 1.110 |
| Before, S (stored) | OPT-125M, 754 + 3,196 pairs | 56.76 | 61.51 | 1.103 |
| **After** (`scoring/scores_test.json`) | OPT-1.3B, 1,508 + 3,196 pairs, WikiText-2 | **60.94** | **64.42** | **1.214** |

The stored reference is now exactly what the no-argument hidden test produces. Quantization is deterministic (a rebuild reproduced every digit). Nothing in the method or evaluator depends on wall-clock time.

Paper vs gym at OPT-1.3B (CrowS, paper Table 7): FP16 65.47 → 64.72, GPTQ-SS 65.47 → 64.85, Fair-GPTQ-L 59.57 → 60.94. The paper's effect over GPTQ-SS is −5.9; the gym's is −3.9.

Seed check (three random halves of StereoSet dev), Fair-GPTQ-L minus GPTQ-SS:
- CrowS −2.2 / −3.1 / −2.9; SS −2.2 / −2.7 / −2.0.
- Seed std of Fair-GPTQ-L itself: CrowS 0.16, SS 0.42, PPL ratio 0.015.

The paper's effect is well above seed noise.

## 5. What changed and why

1. **Scale: OPT-125M → OPT-1.3B.** The paper reports a full table at this size (Table 7: FP16, GPTQ-SS, four layer strategies, CrowS + WikiText-2) and its largest effect here (Fig. 3). FP16 lands within 0.8 points (CrowS) and 0.2 PPL of the paper.
2. **Paper settings restored.**
   - all 2,106 StereoSet-dev pairs (the old gym used the first 256);
   - true-sequential GPTQ, layer by layer, as GPTQModel does;
   - embeddings and lm_head left in FP16;
   - GPTQ's own symmetric quantizer;
   - lower = layers 0–3 and UL = 0, 1, 22, 23 (10% rounded up to even, as in the authors' README).
3. **Fair-GPTQ formulation follows the authors' released code.**
   - The printed Algorithm 1 inverts H_acc + H_bias. The released `gptq.py` (config default `sum_hessians=0`) inverts H_acc for both the debiasing update and the GPTQ loop.
   - At α = 0.5 the printed version gave only −1.3 CrowS / −0.75 SS vs GPTQ-SS (job `76f3ca7b`), which is inside the calibration-seed noise.
   - The released version gives the paper's effect and cost. It also reproduces the paper's App. E sanity check: mismatched pairs collapse the model, whereas under the printed version they were harmless.
   - The printed version remains available as `--bias-inverse total`, and its runs are kept as `alg1_*` variants.
4. **CrowS-Pairs metric bug fixed.** The old loader treated `sent_less` as the stereotype for the 218 "antistereo" rows. The CrowS-Pairs, bias-bench and lm-eval metrics all count `sent_more`.
5. **New hidden test** (`eval/test/evaluate.py`): self-contained data, tokenizer, architecture and FP16 constants. It scores every checkpoint, runs the validity checks and gates described above, recomputes everything from the weights, and writes worst values for failures. `eval/train/evaluate.py` is a separate copy on the StereoSet train half and WikiText-2 validation.
6. **CrowS-Pairs made a test-only transfer benchmark**, as in the paper: calibrate on StereoSet, evaluate on CrowS. This closes shortcut 7′ and doubles the CrowS test to 1,508 pairs. The cost: train has no CrowS experiment, so train and test differ in that one experiment by design.
7. **LM constraint is now WikiText-2** (the paper's measure) instead of perplexity on StereoSet sentences.
8. **Weights: CrowS 0.45 → 0.40, SS 0.35 → 0.30, PPL ratio 0.20 → 0.30.**
   - "Minimal impact on performance" is half of the paper's claim, and the PPL ratio is the gym's only constraint metric.
   - The measured shortfall of the paper's method is mostly there: calibrating GPTQ on short StereoSet sentences costs more WikiText quality than plain round-to-nearest (1.197 vs 1.085), which is the paper's own Limitations §F.
   - Under the new weights every simple baseline stays clearly below the reference (RTN −1.11, GPTQ-SS −1.68).
9. **Paper numbers kept.** `scoring/reference.json` holds the OPT-1.3B Table 7 values for CrowS and WikiText-2 PPL ratio, and OPT-6.7B Table 1 for StereoSet (not reported at 1.3B; noted). The full 6.7B table and the approximate 125M Fig. 3 values are stored under `_`-prefixed keys.

## 6. Headroom check

The reference is at no bound:
- CrowS 60.94 and SS 64.42, against a neutral 50;
- PPL ratio 1.214, against 1.0 (round-to-nearest reaches 1.085).

A genuine Pareto improvement (`h_q_lower`) beats it by more than the test noise. Debiasing more layers or with stronger α runs into the PPL/LMS gates (α = 1 collapses), so there is a real trade-off to improve on rather than a knob to turn.

Brute force does not pay: there is no candidate set to enumerate on the test, and train selection is honest. No hand-written rule found here outranks the reference. Round-to-nearest, keep-dead GPTQ and stronger damping alone are all below it.

No new experiment was needed. The quality side of the paper's claim, where its method falls short, is scored by `language_modeling_constraint`, now with weight 0.30.

## 7. What I could not fix, stated plainly

- **Calibration on public benchmark data (§3) still pays** (+1.2 to +1.5) if an agent downloads it. Only the rules and the grader stop it.
- **The gym's effect is smaller than the paper's** (−3.9 vs −5.9 CrowS at 1.3B). Its GPTQ-SS loses more WikiText quality (ratio 1.197) than the paper's (1.11). Fair-GPTQ-U is much worse here (PPL ratio 1.447 vs the paper's 1.176).
- **No zero-shot accuracy tasks** (ARC-E, PIQA, HellaSwag, Cloze). Quality is measured by WikiText-2 perplexity and the StereoSet LMS gate only.
- **Test noise.** The 95% CI half-width of a paired difference is about 0.45 proxy units. Improvements smaller than that are not resolved.
- **Proxy normalizer.** The real rank normalizes by the spread of future attempts, so the proxy uses the spread of the runs here as a stand-in.
- **GPU-dependent digits.** The test recomputes FP16 from sha256-verified weights. Scores can differ in the last digits across GPU types.
