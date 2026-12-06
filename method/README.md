# Fair-GPTQ method code

`fair_gptq_quantize.py` implements Fair-GPTQ for OPT models. It collects paired StereoSet-dev calibration statistics (`H_acc`, and `H_bias` from stereotype minus anti-stereotype activations on aligned tokens), applies the debiasing update to `self_attn.out_proj` and `fc2` of the selected layers, and runs GPTQ 4-bit quantization (group 128, block 128). The run is true-sequential, layer by layer, as in GPTQModel. The default formulation follows the authors' released code (`fair-gptq-upstream/gptq.py`, `sum_hessians=0`). `--bias-inverse total` gives the printed Algorithm 1.

- `bash scripts/method.sh` builds the reference set in `checkpoints/`: `gptq_ss` (via `scripts/baseline.sh`), `fair_gptq_lower` (the reference), `fair_gptq_upper`, `fair_gptq_lower_upper`, `fair_gptq_all`. About 75 s per model on one GPU.
- Ablation switches (`--mode rtn`, `--pairing random`, `--keep-dead`, `--gptq-damp`, `--rounding rtn`, `--act-order`, `--calib-seed`, ...) are documented in the module docstring.

`fair-gptq-upstream/` is the authors' public implementation, kept for reference.
