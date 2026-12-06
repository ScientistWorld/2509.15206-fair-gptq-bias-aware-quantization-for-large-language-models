# Paper's Method

## Key Contribution

Fair-GPTQ adds a group-fairness term to the GPTQ post-training quantization objective. Paired stereotype / anti-stereotype calibration inputs (X0, X1) enter the layer-wise objective as `||W X0 - W' X0||^2 + ||W X1 - W' X1||^2 + alpha ||W' (X0 - X1)||^2`, so the rounding is steered toward weights that shrink the paired representation gap.

## Approach

- For each linear layer: `H_acc = X0 X0^T + X1 X1^T` and `H_bias = 2 alpha dX dX^T` with `dX = X0 - X1` on aligned token positions.
- On the selected matrices (attention `out_proj` and `fc2` of the selected layers), apply the debiasing update `W <- W - (H^{-1} H_bias W^T)^T`, then run the usual GPTQ column-wise 4-bit quantization with Hessian error compensation. All other matrices get plain GPTQ.
- Settings from the paper: calibration on all 2,106 StereoSet-dev intrasentence pairs; 4-bit symmetric quantization, group size 128, block size 128. Layer strategies: lower 10%, upper 10%, lower+upper 5% each (alpha = 0.5), and all layers (alpha = 0.1).
- Which H is inverted: the printed Algorithm 1 writes `H = H_acc + H_bias`. The authors' released implementation (`method/fair-gptq-upstream/gptq.py`, config default `sum_hessians=0`) inverts `H_acc` in both the debiasing update and the GPTQ loop. Only the released formulation reproduces the paper's OPT-1.3B effect size, so it is the gym's reference (see `HARDENING.md`).

## Main Claims

Fair-GPTQ lowers stereotype preference (CrowS-Pairs, StereoSet) relative to FP16 and GPTQ baselines while keeping 4-bit weights and most zero-shot quality. Debiasing the lower layers gives the largest reduction. At OPT-1.3B (paper Table 7) CrowS-Pairs drops from 65.47 (GPTQ-SS) to 59.57 (lower layers), with WikiText-2 perplexity rising from 15.50 to 17.43 (FP16 13.97).
