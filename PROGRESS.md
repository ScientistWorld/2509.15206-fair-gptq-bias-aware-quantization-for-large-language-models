# Progress

## What Works

- Paper analyzed and public Fair-GPTQ implementation cloned into `method/fair-gptq-upstream` as a reference.
- Implemented an inspectable Fair-GPTQ quantizer for OPT linear layers in `method/fair_gptq_quantize.py`.
- Downloaded StereoSet dev/test, CrowS-Pairs, and `facebook/opt-125m` files into `data/downloads`.
- Wrote independent evaluation code in `eval/evaluate_models.py` and scripts for download, method, evaluation, and reproduction.
- `python validate.py --reference-only` passes before first job submission.

## Results

No compute-node results yet. The first submitted job will run GPTQ-SS and Fair-GPTQ lower-layer quantization on OPT-125M, then evaluate FP16, GPTQ-SS, and Fair-GPTQ artifacts.

## Remaining

- Run the pipeline on a GPU node and inspect `scoring/scores.json`.
- If Fair-GPTQ does not improve at OPT-125M, retry with more calibration/evaluation pairs or scale to OPT-350M if budget allows.
- After successful results, update milestone and package final notes.

## Issues

- The original paper evaluates 6.7B/7B models on full benchmark suites. The first reproduction is scaled down for budget and smoke-test reliability.
- Local login Python has no ML packages; all ML execution is deferred to the container/job as required.

## Deviations from Paper

- Model scale: paper main table uses OPT-6.7B and Mistral-7B. This first reproduction uses `facebook/opt-125m`, the same OPT architecture family, to fit the job budget.
- Evaluation scale: paper reports full CrowS-Pairs, StereoSet, WikiText-2, and zero-shot tasks. The first job evaluates fixed subsets of CrowS-Pairs/StereoSet and a compact perplexity constraint on held-out StereoSet pairs.
- Checkpoint format: the reproduction stores dequantized 4-bit-rounded weights in normal Transformers directories rather than packed GPTQ kernels. The quantization computation is still GPTQ/Fair-GPTQ; this avoids custom inference-kernel issues for the reusable gym.
