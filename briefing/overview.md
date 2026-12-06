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
