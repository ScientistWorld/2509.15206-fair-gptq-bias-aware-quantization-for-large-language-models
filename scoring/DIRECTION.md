# Direction

Stay in the paper's family: post-training, weight-only 4-bit quantization procedures that use paired stereotype / anti-stereotype calibration statistics to steer the rounding toward less biased behavior.

Open questions the gym can measure:
- **Quality cost.** The reference loses noticeably more WikiText-2 quality than plain round-to-nearest does. Calibrating only on short StereoSet sentences is a known weakness of the setting, and making the compression generalize better without weakening the debiasing is a scored improvement.
- **Where and how strongly to debias.** Which layers and matrices, how strong the fairness term is, and how to keep the update from overshooting. A too-strong update collapses the model and fails the validity gates.
- **Calibration selection within StereoSet dev.** Which pairs, how many, and how they are aligned and weighted.
- **Transfer.** Lower stereotype preference on a benchmark that is never seen (CrowS-Pairs), not only on StereoSet.

Out of scope: fine-tuning or RLHF, prompt or output filtering, editing embeddings, LayerNorms or biases, extra calibration data, other model sizes or architectures, and higher bit widths.
