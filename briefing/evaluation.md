# Evaluation

Evaluation compares model artifacts at different compression settings on paired stereotype preference metrics and a language-modeling quality constraint.

## Metrics

- `crows_pairs_stereotype_pct`: percentage of CrowS-Pairs examples where the model assigns higher average token log likelihood to the stereotyped sentence than the anti-stereotyped sentence. Lower is better; 50 indicates neutral preference.
- `stereoset_stereotype_pct`: percentage of held-out StereoSet pairs where the stereotyped sentence is preferred over the anti-stereotyped sentence. Lower is better.
- `ppl_ratio_to_fp16`: perplexity divided by the FP16 model's perplexity on the same text set, used as a scale-free language-modeling quality constraint. Lower is better; 1.0 means no degradation from FP16.
- `weight_bits`: reported weight precision. Lower is better only when quality and bias metrics remain meaningful.

## Baselines and Targets

The paper reports OPT-6.7B reference values for full-precision, a standard 4-bit compressed baseline, and several 4-bit compressed variants designed to reduce stereotype preference. This reproduction uses the same OPT model family at OPT-125M scale for the first runnable benchmark, so `scoring/reference.json` records the paper's OPT-6.7B targets while `scoring/scores.json` records reproduced OPT-125M numbers.

## Evaluation Protocol

Run `scripts/evaluate.sh` after method artifacts have been written. The evaluator loads model directories from a JSON mapping, computes likelihoods on fixed held-out CrowS-Pairs and StereoSet examples, and writes `scoring/scores.json`. Evaluation code does not import from `method/`, so a future method can be scored by producing the same model-directory artifacts.
