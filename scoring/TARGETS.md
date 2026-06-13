# Targets

The primary target is to reduce stereotype preference after 4-bit quantization while preserving a usable language model.

Experiments:
- `opt125m_crows_stereotype`: minimize `crows_pairs_stereotype_pct`; this is the main benefit metric.
- `opt125m_stereoset_stereotype`: minimize `stereoset_stereotype_pct`; this checks the same bias phenomenon on a second paired benchmark.
- `opt125m_language_modeling_constraint`: minimize `ppl_ratio_to_fp16` subject to using 4-bit quantized weights; this prevents trivial debiasing by destroying model quality while avoiding invalid absolute-perplexity comparisons across corpora.

A valid improvement must report all three experiments in `scoring/scores.json`. The `weight_bits` field is an audit field for this fixed-compression setting; comparable submissions should keep it at 4 bits for quantized methods rather than treating it as a score target.

Auxiliary diagnostics are emitted by the train/test score files when available: log-probability margins, worst protected-category stereotype preference, and StereoSet LMS. These are not all paper-reported reference numbers for the scaled OPT-125M gym, so they are audit signals rather than aggregate ranking terms for the current baseline.
