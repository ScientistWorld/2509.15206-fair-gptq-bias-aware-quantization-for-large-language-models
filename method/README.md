# Fair-GPTQ Reproduction Method

This directory contains a faithful small-scale implementation of Fair-GPTQ for OPT models.

The implementation accumulates GPTQ activation Hessians from paired StereoSet calibration
sentences, adds Fair-GPTQ's paired-input bias Hessian for selected residual-output matrices
(`self_attn.out_proj` and `fc2`), applies the paper's debiasing update, and then runs
GPTQ-style column-wise 4-bit symmetric quantization with Hessian compensation.

The vendored `fair-gptq-upstream/` directory is the authors' public implementation reference.

