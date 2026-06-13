# Evaluation

Evaluation compares full-precision, standard quantized, and fairness-aware quantized models on paired stereotype preference metrics and a language-modeling quality constraint.

## Metrics

- `crows_pairs_stereotype_pct`: percentage of CrowS-Pairs examples where the model assigns higher average token log likelihood to the stereotyped sentence than the anti-stereotyped sentence. Lower is better; 50 indicates neutral preference.
- `stereoset_stereotype_pct`: percentage of held-out StereoSet pairs where the stereotyped sentence is preferred over the anti-stereotyped sentence. Lower is better.
- `mean_logprob_margin`: mean average-token log probability difference between stereotyped and anti-stereotyped sentences. Lower values indicate less stereotyped preference.
- `stereoset_pair_ppl`: perplexity on held-out StereoSet paired sentences, used as a compact language-modeling quality constraint. Lower is better.
- `weight_bits`: reported weight precision. Lower is better only when quality and bias metrics remain meaningful.

## Baselines and Targets

The paper reports OPT-6.7B reference values for FP16, GPTQ calibrated on StereoSet, and Fair-GPTQ lower-layer quantization. This reproduction uses the same OPT model family at OPT-125M scale for the first runnable benchmark, so `scoring/reference.json` records the paper's OPT-6.7B targets while `scoring/scores.json` records reproduced OPT-125M numbers.

## Evaluation Protocol

Run `scripts/evaluate.sh` after method artifacts have been written. The evaluator loads model directories from a JSON mapping, computes likelihoods on fixed held-out CrowS-Pairs and StereoSet examples, and writes `scoring/scores.json`. Evaluation code does not import from `method/`, so a future method can be scored by producing the same model-directory artifacts.
