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
