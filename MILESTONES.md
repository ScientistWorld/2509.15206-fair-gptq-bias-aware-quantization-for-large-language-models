# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-13 03:05] - core_claim
- Implemented Fair-GPTQ's paired-input Hessian correction and GPTQ quantization loop for OPT linear layers.
- Previous compute job showed Fair-GPTQ lower-layer quantization reducing CrowS-Pairs and StereoSet stereotype preference relative to GPTQ-SS at the same 4-bit weight constraint on OPT-125M.
- Utility constraint is tracked as perplexity ratio to the FP16 model.

## Stop Justification
- Not stopping. Submitting an expansion job for additional Fair-GPTQ layer strategies.
