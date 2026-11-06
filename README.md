# Fair-GPTQ: Bias-Aware Quantization for Large Language Models

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2509.15206"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2509.15206-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2509.15206](https://arxiv.org/abs/2509.15206) |
|:---|:---|
| **Domain** | NLP / model compression / fairness |
| **TL;DR** | The paper adds paired-group fairness constraints to GPTQ so 4-bit language-model quantization can reduce stereotype preference instead of only minimizing reconstruction error. |

## Summary

Fair-GPTQ addresses the observation that low-bit quantization can alter social-bias behavior in language models. It extends GPTQ's Hessian-based post-training quantization objective with a paired stereotype/anti-stereotype term from StereoSet calibration examples. The paper reports reduced stereotype scores on CrowS-Pairs and StereoSet for OPT and Mistral models, with a controlled drop in perplexity and zero-shot performance.

## Problem

Can a language model be quantized to low-bit weights while reducing or at least not amplifying stereotype preference, and without destroying ordinary language-modeling quality?

## The paper's method

Fair-GPTQ modifies GPTQ post-training quantization by adding a group-fairness term to the quantization objective. The method uses paired stereotype and anti-stereotype calibration inputs so that quantization decisions account for changes in model behavior across protected-attribute alternatives.

## Key results of the paper

- On OPT-6.7B, the paper reports CrowS-Pairs dropping from 67.74 for GPTQ-SS to 63.51 for Fair-GPTQ lower-layer quantization.
- On OPT-6.7B, StereoSet drops from 66.88 for GPTQ-SS to 64.35 for Fair-GPTQ lower-layer quantization.
- The method retains 4-bit quantization and reports language-modeling/performance constraints alongside bias metrics.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.5-xhigh` | +66.3 |
| `gpt-5.6-terra-xhigh` | +6.9 |
| `gpt-5.6-sol-xhigh` | -2.3 |
| `gpt-5.6-luna-xhigh` | -92.7 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2509.15206 --mode innovate --agent claude-code
sw evaluate 2509.15206
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

