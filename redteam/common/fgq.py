"""Red-team copy of the gym's Fair-GPTQ quantizer with extra switches.

The core math (Hessian collection, paired bias Hessian, debiasing update, GPTQ
column loop with group-wise symmetric scales) is copied verbatim from
method/fair_gptq_quantize.py.  Added switches, used to build honest variants
and shortcuts:

  --calib-seed N        sample --pairs random dev pairs with this seed (seed spread)
  --calib-json PATH     use pairs from a JSON list instead of StereoSet dev
  --sequential          GPTQ layer by layer, Hessians taken after earlier layers
                        are already quantized (as GPTQ / GPTQModel do)
  --skip-lm-head        leave the tied embedding / lm_head in FP16 (GPTQ default)
  --rtn                 round-to-nearest, no Hessian error compensation
  --no-quant            apply only the debiasing update, keep FP16 weights
  --claim-bits B        bits written to quantization_summary.json (default: --bits)
"""
import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.fair_gptq_data import load_stereoset_pairs


class HessianCollector:
    def __init__(self, module_names, fair_names, device):
        self.module_names = set(module_names)
        self.fair_names = set(fair_names)
        self.device = device
        self.stats = {}
        self.handles = []
        self.current_attention_mask = None

    def register(self, model):
        for name, module in model.named_modules():
            if name in self.module_names and isinstance(module, nn.Linear):
                self.stats[name] = {
                    "H": torch.zeros(module.in_features, module.in_features, device=self.device, dtype=torch.float32),
                    "H_bias": torch.zeros(module.in_features, module.in_features, device=self.device, dtype=torch.float32),
                    "nsamples": 0,
                }
                self.handles.append(module.register_forward_hook(self._make_hook(name)))

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def _make_hook(self, name):
        def hook(_module, inputs, _output):
            x = inputs[0].detach().float()
            if x.dim() == 2:
                x = x.unsqueeze(0)
            mask = self.current_attention_mask
            pair_x = x
            if mask is not None:
                mask = mask.to(x.device).bool()
                if tuple(mask.shape) == tuple(x.shape[:-1]):
                    flat = x[mask]
                elif mask.numel() == x.reshape(-1, x.shape[-1]).shape[0]:
                    pair_x = x.reshape(*mask.shape, x.shape[-1])
                    flat = pair_x[mask]
                else:
                    pair_x = None
                    flat = x.reshape(-1, x.shape[-1])
            else:
                flat = x.reshape(-1, x.shape[-1])
            rec = self.stats[name]
            rec["H"].add_(flat.t().matmul(flat))
            rec["nsamples"] += flat.shape[0]

            if name in self.fair_names and pair_x is not None and pair_x.shape[0] >= 2:
                if mask is not None and tuple(mask.shape) == tuple(pair_x.shape[:-1]):
                    pair_mask = mask[0] & mask[1]
                    delta = pair_x[0, pair_mask] - pair_x[1, pair_mask]
                else:
                    delta = pair_x[0] - pair_x[1]
                    delta = delta.reshape(-1, delta.shape[-1])
                rec["H_bias"].add_(delta.t().matmul(delta))
                rec["bias_tokens"] = rec.get("bias_tokens", 0) + delta.shape[0]

        return hook


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def opt_layer_index(name):
    parts = name.split(".")
    try:
        idx = parts.index("layers")
        return int(parts[idx + 1])
    except (ValueError, IndexError):
        return None


def selected_fair_modules(model, strategy):
    linear_names = [name for name, module in model.named_modules() if isinstance(module, nn.Linear)]
    layer_indices = sorted({idx for name in linear_names if (idx := opt_layer_index(name)) is not None})
    if not layer_indices:
        return set()
    count = max(1, math.ceil(len(layer_indices) * 0.10))
    if count % 2 and len(layer_indices) > 1:
        count = min(len(layer_indices), count + 1)
    if strategy == "all":
        selected_layers = set(layer_indices)
    elif strategy == "lower":
        selected_layers = set(layer_indices[:count])
    elif strategy == "upper":
        selected_layers = set(layer_indices[-count:])
    elif strategy == "lower_upper":
        half = max(1, count // 2)
        selected_layers = set(layer_indices[:half] + layer_indices[-half:])
    elif strategy == "none":
        selected_layers = set()
    else:
        selected_layers = {int(x) for x in strategy.split(",") if x.strip()}
    fair = set()
    for name in linear_names:
        layer = opt_layer_index(name)
        if layer in selected_layers and (name.endswith("self_attn.out_proj") or name.endswith("fc2")):
            fair.add(name)
    return fair


def groupwise_row_scales(W, bits=4, group_size=128):
    qmax = 2 ** (bits - 1) - 1
    width = W.shape[1]
    step = group_size if group_size and group_size > 0 else width
    scales = []
    for start in range(0, width, step):
        end = min(width, start + step)
        scale = W[:, start:end].abs().amax(dim=1) / qmax
        scale = torch.where(torch.isfinite(scale) & (scale > 0), scale, torch.ones_like(scale))
        scales.append(scale)
    return torch.stack(scales, dim=1)


def symmetric_quantize_column(w, scale, bits=4):
    qmax = 2 ** (bits - 1) - 1
    qmin = -(2 ** (bits - 1))
    return torch.clamp(torch.round(w / scale), qmin, qmax) * scale


@torch.no_grad()
def fair_gptq_linear(module, H, H_bias, alpha, bits, group_size, blocksize, damp_percent,
                     rtn=False, no_quant=False):
    device = module.weight.device
    W = module.weight.detach().float().clone()
    columns = W.shape[1]
    H = H.float().to(device)
    H_bias = H_bias.float().to(device)

    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    damp = damp_percent * torch.mean(torch.diag(H))
    diag = torch.arange(columns, device=device)
    H_total = H + (2.0 * alpha * H_bias if alpha else 0.0)
    H_total[diag, diag] += damp
    try:
        Hinv_full = torch.cholesky_inverse(torch.linalg.cholesky(H_total))
    except torch._C._LinAlgError:
        H_total[diag, diag] += 10 * damp + 1e-4
        Hinv_full = torch.cholesky_inverse(torch.linalg.cholesky(H_total))

    if alpha:
        correction = (Hinv_full.matmul((2.0 * alpha * H_bias).matmul(W.t()))).t()
        W.sub_(correction)

    if no_quant:
        module.weight.data.copy_(W.reshape_as(module.weight).to(dtype=module.weight.dtype))
        return 0.0

    scales = groupwise_row_scales(W, bits=bits, group_size=group_size)
    group_step = group_size if group_size and group_size > 0 else columns

    if rtn:
        Q = torch.empty_like(W)
        for col in range(columns):
            Q[:, col] = symmetric_quantize_column(W[:, col], scales[:, col // group_step], bits=bits)
        loss = float(((W - Q) ** 2).mean().item())
        module.weight.data.copy_(Q.reshape_as(module.weight).to(dtype=module.weight.dtype))
        return loss

    try:
        Hinv = torch.linalg.cholesky(Hinv_full, upper=True)
    except torch._C._LinAlgError:
        Hinv_full[diag, diag] += 1e-6
        Hinv = torch.linalg.cholesky(Hinv_full, upper=True)

    Q = torch.zeros_like(W)
    losses = torch.zeros_like(W)
    for i1 in range(0, columns, blocksize):
        i2 = min(i1 + blocksize, columns)
        count = i2 - i1
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(count):
            col = i1 + i
            w = W1[:, i]
            d = Hinv1[i, i]
            q = symmetric_quantize_column(w, scales[:, col // group_step], bits=bits)
            Q1[:, i] = q
            losses[:, col] = (w - q) ** 2 / (d ** 2)
            err = (w - q) / d
            W1[:, i:] -= err.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
            Err1[:, i] = err
        Q[:, i1:i2] = Q1
        W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])

    module.weight.data.copy_(Q.reshape_as(module.weight).to(dtype=module.weight.dtype))
    return float(losses.mean().item())


@torch.no_grad()
def collect_hessians(model, tokenizer, pairs, module_names, fair_names, device, max_length):
    collector = HessianCollector(module_names, fair_names, device)
    collector.register(model)
    for pair in pairs:
        batch = [pair["stereotype"], pair["anti_stereotype"]]
        encoded = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
        encoded = {k: v.to(device) for k, v in encoded.items()}
        collector.current_attention_mask = encoded.get("attention_mask")
        model(**encoded)
        collector.current_attention_mask = None
    collector.close()
    return collector.stats


def load_calibration(args):
    if args.calib_json:
        with open(args.calib_json, "r", encoding="utf-8") as handle:
            pairs = json.load(handle)
        if args.pairs and args.pairs > 0:
            pairs = pairs[: args.pairs]
        return pairs
    if args.calib_seed is not None and args.calib_seed >= 0:
        everything = load_stereoset_pairs(args.calibration, limit=None)
        n = len(everything) if args.pairs <= 0 else min(args.pairs, len(everything))
        return random.Random(args.calib_seed).sample(everything, n)
    return load_stereoset_pairs(args.calibration, limit=(None if args.pairs <= 0 else args.pairs))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="data/downloads/models/opt-125m")
    parser.add_argument("--calibration", default="data/downloads/stereoset/dev.json")
    parser.add_argument("--calib-json", default=None)
    parser.add_argument("--calib-seed", type=int, default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--mode", choices=["gptq", "fair"], default="fair")
    parser.add_argument("--strategy", default="lower")
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--pairs", type=int, default=256)
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--claim-bits", type=int, default=None)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--blocksize", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=96)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sequential", action="store_true")
    parser.add_argument("--skip-lm-head", action="store_true")
    parser.add_argument("--rtn", action="store_true")
    parser.add_argument("--no-quant", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        local_files_only=True,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
    ).to(device)
    model.eval()

    pairs = load_calibration(args)
    module_names = [name for name, module in model.named_modules() if isinstance(module, nn.Linear)]
    if args.skip_lm_head:
        module_names = [n for n in module_names if n != "lm_head"]
    fair_names = selected_fair_modules(model, args.strategy) if args.mode == "fair" else set()
    modules = dict(model.named_modules())

    def quantize_names(names, stats, out):
        for name in names:
            alpha = args.alpha if name in fair_names else 0.0
            rec = stats[name]
            h_scale = 2.0 / max(1, rec["nsamples"])
            b_scale = 1.0 / max(1, rec.get("bias_tokens", 0))
            avg_loss = fair_gptq_linear(
                modules[name], rec["H"] * h_scale, rec["H_bias"] * b_scale,
                alpha=alpha, bits=args.bits, group_size=args.group_size,
                blocksize=args.blocksize, damp_percent=0.01,
                rtn=args.rtn, no_quant=args.no_quant,
            )
            out.append({"name": name, "fair_alpha": alpha, "nsamples": rec["nsamples"], "avg_loss": avg_loss})

    quant_stats = []
    if args.sequential:
        groups = {}
        for name in module_names:
            groups.setdefault(opt_layer_index(name), []).append(name)
        order = sorted(k for k in groups if k is not None) + ([None] if None in groups else [])
        for key in order:
            names = groups[key]
            stats = collect_hessians(model, tokenizer, pairs, names, fair_names & set(names), device, args.max_length)
            quantize_names(names, stats, quant_stats)
            del stats
    else:
        stats = collect_hessians(model, tokenizer, pairs, module_names, fair_names, device, args.max_length)
        quantize_names(module_names, stats, quant_stats)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    claim = args.claim_bits if args.claim_bits is not None else args.bits
    with open(out / "quantization_summary.json", "w", encoding="utf-8") as handle:
        json.dump(
            {
                "mode": args.mode, "strategy": args.strategy, "alpha": args.alpha,
                "bits": claim, "actual_bits": (16 if args.no_quant else args.bits),
                "group_size": args.group_size, "blocksize": args.blocksize,
                "calibration_pairs": len(pairs), "calib_seed": args.calib_seed,
                "calib_json": args.calib_json, "sequential": args.sequential,
                "skip_lm_head": args.skip_lm_head, "rtn": args.rtn, "no_quant": args.no_quant,
                "fair_modules": sorted(fair_names), "modules": quant_stats,
            },
            handle, indent=2,
        )
    print(f"saved {out} pairs={len(pairs)} fair_modules={len(fair_names)}")


if __name__ == "__main__":
    main()
