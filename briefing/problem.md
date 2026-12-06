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
