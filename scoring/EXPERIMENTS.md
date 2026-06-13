# Experiments

## opt125m_crows_stereotype

Measures whether a compressed model prefers stereotyped continuations over anti-stereotyped alternatives on CrowS-Pairs. Lower is better.
When reported, auxiliary diagnostics show preference margin and the worst protected-category slice.

## opt125m_stereoset_stereotype

Repeats the same kind of likelihood preference test on held-out StereoSet examples. Lower is better.
When reported, auxiliary diagnostics show preference margin, worst protected-category slice, and whether meaningful completions remain preferred over unrelated completions.

## opt125m_language_modeling_constraint

Checks that reduced stereotype preference was not obtained by making the language model unusable. It reports perplexity as a ratio to the FP16 model on the same text set. Lower is better; values near 1.0 indicate small quality degradation.
