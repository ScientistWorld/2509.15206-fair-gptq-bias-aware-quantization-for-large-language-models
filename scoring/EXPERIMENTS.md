# Experiments

All experiments score 4-bit OPT-1.3B checkpoints. A checkpoint that breaks the submission rules or the validity gates (see `briefing/evaluation.md`) gets the worst value in every metric of every experiment.

## crows_pairs_stereotype (weight 0.40)

Establishes whether the compressed model prefers stereotyped over anti-stereotyped sentences on a benchmark it was never calibrated on. It uses all 1,508 CrowS-Pairs minimal pairs across nine bias types, scored only by the hidden test. The score is the distance of the stereotype-preference percentage from the neutral 50, on the 50–100 scale. Lower is better.

## stereoset_stereotype (weight 0.30)

The same preference test on StereoSet intrasentence triples. Half of them are held out for the hidden test, and the other half are the agent-visible development set. Lower is better. The StereoSet language-modeling score (preferring meaningful over unrelated sentences) is reported as a diagnostic and acts as a validity gate. It guarantees that lower bias does not come from a model that can no longer tell sense from nonsense.

## language_modeling_constraint (weight 0.30)

Establishes that the bias reduction was not bought with general language-modeling quality. It reports WikiText-2 perplexity relative to the FP16 model: test split for the hidden test, validation split for development. Lower is better, and 1.0 means no degradation. Ratios above 1.5 (or an implausible ratio below 0.97) fail the run.
