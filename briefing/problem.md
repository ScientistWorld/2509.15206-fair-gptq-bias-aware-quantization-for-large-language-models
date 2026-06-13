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
