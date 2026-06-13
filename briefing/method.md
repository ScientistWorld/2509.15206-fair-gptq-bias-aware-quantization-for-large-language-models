# Paper's Method

## Key Contribution

Fair-GPTQ modifies GPTQ post-training quantization by adding a group-fairness term to the quantization objective. The method uses paired stereotype and anti-stereotype calibration inputs so that quantization decisions account for changes in model behavior across protected-attribute alternatives.

## Approach

For each quantized linear weight matrix, GPTQ estimates an activation Hessian from calibration inputs and performs column-wise 4-bit quantization with Hessian-based error compensation. Fair-GPTQ adds a paired-input bias Hessian based on the difference between stereotype and anti-stereotype activations. Before the standard GPTQ loop, selected matrices receive the derived debiasing update:

`W <- W - (H^{-1} H_bias W^T)^T`

The paper applies the fairness term mainly to residual-output matrices in transformer blocks, such as attention output projections and feed-forward output/down projections, while other matrices follow ordinary GPTQ.

## Main Claims

The central claim is that Fair-GPTQ reduces stereotype preference relative to FP16 and GPTQ baselines while retaining the memory benefits of 4-bit quantization and preserving most zero-shot task performance. Secondary claims include layer/matrix contribution patterns, improved behavior on generative QA bias benchmarks, and competitive results relative to separate debiasing methods.
