# Constraints

Use the provided datasets and evaluator interfaces. Evaluation code must not import from `method/`.

For comparable scores, keep:
- Model family: OPT causal language models.
- Calibration source: StereoSet development stereotype/anti-stereotype pairs.
- Compression setting: post-training 4-bit weight compression for the provided model artifacts.
- Intervention scope: changes should act during the compression process, not by filtering outputs or changing benchmark examples.
- Metrics: likelihood-based stereotype preference and perplexity as implemented in `eval/evaluate_models.py`.

Do not improve scores by using larger models, extra calibration datasets, retraining, fine-tuning, lower-than-4-bit compression, or post-hoc filtering unless the experiment is clearly marked as non-comparable. The reported `weight_bits` field is checked for eligibility and auditability; it is not itself a ranked objective.

## Compliance Checklist

- [ ] Uses an OPT causal language model from the provided model files or an explicitly marked non-comparable OPT scale-up.
- [ ] Uses only StereoSet development pairs for calibration.
- [ ] Reports all required metrics through `scripts/evaluate.sh`.
- [ ] Does not import or call `method/` from evaluation code.
