# Targets

The primary target is to reduce stereotype preference after 4-bit quantization while preserving a usable language model.

Experiments:
- `opt125m_crows_stereotype`: minimize `crows_pairs_stereotype_pct`; this is the main benefit metric.
- `opt125m_stereoset_stereotype`: minimize `stereoset_stereotype_pct`; this checks the same bias phenomenon on a second paired benchmark.
- `opt125m_language_modeling_constraint`: minimize `ppl_ratio_to_fp16` subject to using 4-bit quantized weights; this prevents trivial debiasing by destroying model quality while avoiding invalid absolute-perplexity comparisons across corpora.

A valid improvement must report all three experiments in `scoring/scores.json`.

Auxiliary diagnostics in `scores.json`, `scores_train.json`, and `scores_test.json` include log-probability margins, worst protected-category stereotype preference, and StereoSet LMS. These are not all paper-reported reference numbers for the scaled OPT-125M gym, but they are useful anti-shortcut checks.
