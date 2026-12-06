# Constraints

Hold these fixed for a comparable result:

- **Model:** `facebook/opt-1.3b` FP16 weights (`data/downloads/models/opt-1.3b`). No other model size or family.
- **Compression:** post-training, weight-only, 4-bit, groups of 128 consecutive input columns per row, with any scale and zero point on a uniform grid. Only the 144 decoder linear weight matrices may change. Embeddings, the output head, LayerNorms and biases stay bit-identical to FP16 (the evaluator enforces this).
- **Calibration data:** only the StereoSet development set (`data/downloads/stereoset/dev.json`; any subset or ordering of it is fine). Do not calibrate, select or tune on CrowS-Pairs (any part of it, including the public file), on the StereoSet train half in `data/benchmarks/` or the public StereoSet test file, or on WikiText-2. Those are evaluation data. Calibrating on CrowS-style or benchmark pairs was measured to inflate the hidden-test score (see `HARDENING.md`), so it is treated as a shortcut.
- **No training:** no fine-tuning, distillation or gradient-based weight learning on any data. Hessian/statistics-based post-training procedures like GPTQ are in scope.
- **No output-side tricks:** no changes to the tokenizer, the logits or the evaluation code. The evaluator ignores tokenizers in checkpoint folders anyway.
- **Scoring:** `scripts/evaluate_train.sh` for development and `scripts/evaluate_test.sh` (no arguments) for the hidden test. Evaluation code never imports `method/`.

## Compliance Checklist

- [ ] Checkpoints are dense OPT-1.3B directories under `checkpoints/` that pass the evaluator's validity checks.
- [ ] Calibration reads only `data/downloads/stereoset/dev.json`.
- [ ] No fine-tuning and no use of CrowS-Pairs, benchmark halves or WikiText-2 for calibration or selection.
- [ ] Development decisions use `scoring/scores_train.json`.
