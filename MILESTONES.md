# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

## Stop Justification
- Stopping at `core_claim_plus`: the core claim is reproduced on multiple layer-selection settings. Remaining work requires larger 6.7B/7B models and full zero-shot/WikiText evaluation, which is beyond the compact validated gym delivered here.
