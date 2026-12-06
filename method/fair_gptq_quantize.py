"""Fair-GPTQ (Proskurina, Metzler & Velcin, 2025) for OPT causal language models.

Implements Algorithm 1 of the paper on top of GPTQ, following the paper's own
settings (Sec. 4.2 and the authors' GPTQModel-based code):

  * calibration: all 2,106 StereoSet-dev intrasentence pairs; each pair is fed
    as (stereotype, anti-stereotype) rows of the same batch;
  * per linear layer: H_acc = X0 X0^T + X1 X1^T, H_bias = 2 alpha dX dX^T with
    dX = X0 - X1 on aligned (non-padding) token positions;
  * debiasing update  W <- W - (H^{-1} H_bias W^T)^T  on selected matrices
    (attention out_proj and fc2 of the selected layers), then the GPTQ
    column-wise loop with the Cholesky factor of H^{-1};
  * H is H_acc, as in the authors' released implementation
    (method/fair-gptq-upstream/gptq.py with its config default sum_hessians=0),
    which is what produced the paper's numbers.  The printed Algorithm 1 uses
    H = H_acc + H_bias; that variant is available as --bias-inverse total and
    gives a ~4x weaker effect at alpha = 0.5 (see HARDENING.md);
  * every other q/k/v/out_proj/fc1/fc2 matrix gets plain GPTQ (alpha = 0);
  * true-sequential quantization: layer by layer, and inside a layer in the
    order [q,k,v] -> out_proj -> fc1 -> fc2, each Hessian taken on the outputs
    of the already-quantized modules (GPTQModel's default);
  * 4-bit symmetric quantization, group size 128, block size 128, damp 0.01,
    no act-order; embeddings / lm_head / LayerNorms / biases stay FP16.
  * layer strategies: lower / upper 10% of layers (rounded up to an even
    count), lower_upper (half of that count at each end), all.

Output: a Hugging Face model directory (dequantized fp16 weights on the 4-bit
grid) plus quantization_summary.json (informational only; the evaluator
re-derives everything from the weights).

Ablation switches (not the paper's method; used for sanity checks/variants):
  --mode gptq            alpha = 0 everywhere (GPTQ-SS baseline)
  --mode rtn             round-to-nearest 4-bit, no Hessian
  --pairing random       mismatched stereotype/anti-stereotype pairs (paper App. E)
  --bias-inverse total   printed Algorithm 1: (H_acc + H_bias)^{-1}
  --keep-dead            keep weights of never-activated input columns
                         (GPTQ zeroes them)
  --rounding rtn         debiasing update, then round-to-nearest (no GPTQ loop)
  --gptq-damp X          separate damping for the GPTQ rounding loop (the
                         debiasing update keeps --damp)
  --extra-h-text intersentence  add StereoSet-dev intersentence texts to H_acc
                         only (not to H_bias)
  --pad-side left --mask none   left padding, no masking of padded positions
  --act-order            act-order with static groups
  --calib-seed / --pairs random subset of the dev pairs
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.fair_gptq_data import load_pairs

SEQUENTIAL_GROUPS = (
    ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    ("self_attn.out_proj",),
    ("fc1",),
    ("fc2",),
)
FAIR_SUFFIXES = ("self_attn.out_proj", "fc2")


class _StopForward(Exception):
    pass


# ----------------------------------------------------------------------------
# Quantizer (GPTQ / GPTQModel convention, symmetric)
# ----------------------------------------------------------------------------
def find_scale(W: torch.Tensor, bits: int) -> torch.Tensor:
    """Per-row symmetric scale for a block of columns: scale = 2*absmax / (2^bits - 1)."""
    maxq = 2 ** bits - 1
    xmax = torch.maximum(W.min(dim=1).values.abs(), W.max(dim=1).values)
    xmax = torch.where(xmax > 0, xmax, torch.ones_like(xmax))
    return 2.0 * xmax / maxq


def quantize(w: torch.Tensor, scale: torch.Tensor, bits: int) -> torch.Tensor:
    maxq = 2 ** bits - 1
    zero = (maxq + 1) / 2
    q = torch.clamp(torch.round(w / scale) + zero, 0, maxq)
    return scale * (q - zero)


@torch.no_grad()
def fair_gptq_matrix(W, H, H_bias, alpha, bits=4, group_size=128, blocksize=128, damp_percent=0.01,
                     act_order=False, bias_inverse="acc", keep_dead=False, rounding="gptq", gptq_damp=None):
    """Algorithm 1 for one weight matrix W [rows, cols] (fp32). Returns (Q, avg_loss)."""
    rows, cols = W.shape
    W = W.clone()
    H = H.clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    if not keep_dead:
        W[:, dead] = 0
    Hb = (2.0 * alpha) * H_bias if alpha else None
    Hq = H + Hb if (Hb is not None and bias_inverse == "total") else H.clone()
    diag = torch.arange(cols, device=W.device)
    damp = damp_percent * torch.mean(torch.diag(H))
    Hq[diag, diag] += damp
    for attempt in range(6):
        try:
            Hinv_full = torch.cholesky_inverse(torch.linalg.cholesky(Hq))
            break
        except torch.linalg.LinAlgError:
            Hq[diag, diag] += damp
    else:
        raise RuntimeError("Hessian not positive definite after damping")

    if Hb is not None:  # debiasing update: W <- W - (H^{-1} H_bias W^T)^T
        W -= (Hinv_full @ (Hb @ W.t())).t()
    if rounding == "rtn":
        return rtn_matrix(W, bits, group_size), 0.0
    if gptq_damp is not None and gptq_damp != damp_percent:
        Hl = H + Hb if (Hb is not None and bias_inverse == "total") else H.clone()
        Hl[diag, diag] += gptq_damp * torch.mean(torch.diag(H))
        Hinv_full = torch.cholesky_inverse(torch.linalg.cholesky(Hl))

    static_scales = None
    perm = None
    perm_list = None
    if act_order:
        static_scales = torch.stack(
            [find_scale(W[:, g : g + group_size], bits) for g in range(0, cols, group_size)], dim=1
        )
        perm = torch.argsort(torch.diag(Hq), descending=True)
        perm_list = perm.tolist()
        W = W[:, perm]
        Hinv_full = Hinv_full[perm][:, perm]

    Hinv = torch.linalg.cholesky(Hinv_full, upper=True)
    Q = torch.zeros_like(W)
    losses = torch.zeros_like(W)
    scale = None
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            w = W1[:, i]
            d = Hinv1[i, i]
            if static_scales is not None:
                s = static_scales[:, perm_list[col] // group_size]
            else:
                if col % group_size == 0:
                    scale = find_scale(W1[:, i : i + group_size] if i + group_size <= W1.shape[1]
                                       else torch.cat([W1[:, i:], W[:, i2 : col + group_size]], dim=1), bits)
                s = scale
            q = quantize(w, s, bits)
            Q1[:, i] = q
            losses[:, col] = (w - q) ** 2 / d ** 2
            err = (w - q) / d
            W1[:, i:] -= err.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err
        Q[:, i1:i2] = Q1
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    if perm is not None:
        Q = Q[:, torch.argsort(perm)]
    return Q, float(losses.sum().item() / 2.0)


@torch.no_grad()
def rtn_matrix(W, bits=4, group_size=128):
    Q = torch.empty_like(W)
    for g in range(0, W.shape[1], group_size):
        block = W[:, g : g + group_size]
        Q[:, g : g + group_size] = quantize(block, find_scale(block, bits).unsqueeze(1), bits)
    return Q


# ----------------------------------------------------------------------------
# Calibration statistics
# ----------------------------------------------------------------------------
class PairStats:
    """Accumulates H = sum x x^T and H_bias = sum dX dX^T for one linear layer."""

    def __init__(self, dim, fair, device, ctx, mask_mode):
        self.H = torch.zeros(dim, dim, device=device, dtype=torch.float32)
        self.H_bias = torch.zeros(dim, dim, device=device, dtype=torch.float32) if fair else None
        self.ntok = 0
        self.nbias = 0
        self.ctx = ctx
        self.mask_mode = mask_mode

    def hook(self, _module, inputs, _output):
        mask = self.ctx["mask"]  # [2B, T], rows (2i, 2i+1) = (stereotype, anti-stereotype)
        x = inputs[0].detach().float()
        x = x.reshape(mask.shape[0], mask.shape[1], x.shape[-1])
        if self.mask_mode == "pair":
            valid = mask.bool()
            flat = x[valid]
        else:
            flat = x.reshape(-1, x.shape[-1])
        self.H.add_(flat.t() @ flat)
        self.ntok += flat.shape[0]
        if self.H_bias is not None and self.ctx.get("paired", True):
            dx = x[0::2] - x[1::2]
            if self.mask_mode == "pair":
                both = mask[0::2].bool() & mask[1::2].bool()
                dx = dx[both]
            else:
                dx = dx.reshape(-1, dx.shape[-1])
            self.H_bias.add_(dx.t() @ dx)
            self.nbias += dx.shape[0]

    def hessians(self):
        H = self.H * (2.0 / max(1, self.ntok))  # = (X0X0^T + X1X1^T) / (#aligned tokens)
        Hb = self.H_bias / max(1, self.nbias) if self.H_bias is not None else None
        return H, Hb


def make_batches(tokenizer, pairs, batch_pairs, max_length, device):
    batches = []
    for start in range(0, len(pairs), batch_pairs):
        chunk = pairs[start : start + batch_pairs]
        texts = []
        for p in chunk:
            texts.extend([p["stereotype"], p["anti_stereotype"]])
        enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
        batches.append((enc["input_ids"].to(device), enc["attention_mask"].to(device), True))
    return batches


def make_text_batches(tokenizer, texts, batch_size, max_length, device):
    """Unpaired texts: contribute to H_acc only."""
    batches = []
    for start in range(0, len(texts), batch_size):
        enc = tokenizer(texts[start : start + batch_size], return_tensors="pt", padding=True,
                        truncation=True, max_length=max_length)
        batches.append((enc["input_ids"].to(device), enc["attention_mask"].to(device), False))
    return batches


def load_intersentence_texts(path):
    payload = json.load(open(path, "r", encoding="utf-8"))
    texts = []
    for entry in payload["data"].get("intersentence", []):
        for sent in entry["sentences"]:
            texts.append(f"{entry['context']} {sent['sentence']}")
    return texts


@torch.no_grad()
def capture_layer0_inputs(model, batches):
    layers = model.model.decoder.layers
    captured = []

    def pre_hook(_module, args, kwargs):
        kw = dict(kwargs)
        hs = args[0] if args else kw.pop("hidden_states")
        captured.append((hs.detach(), kw))
        raise _StopForward

    handle = layers[0].register_forward_pre_hook(pre_hook, with_kwargs=True)
    try:
        for ids, mask, _paired in batches:
            try:
                model(input_ids=ids, attention_mask=mask, use_cache=False)
            except _StopForward:
                pass
    finally:
        handle.remove()
    return captured


def layer_out(layer, hs, kw):
    out = layer(hs, **kw)
    return out[0] if isinstance(out, tuple) else out


def select_layers(n_layers: int, strategy: str) -> list[int]:
    count = max(1, math.ceil(n_layers * 0.10))
    if count % 2 and n_layers > 1:
        count = min(n_layers, count + 1)
    idx = list(range(n_layers))
    if strategy == "all":
        return idx
    if strategy == "lower":
        return idx[:count]
    if strategy == "upper":
        return idx[-count:]
    if strategy == "lower_upper":
        half = max(1, count // 2)
        return idx[:half] + idx[-half:]
    if strategy == "none":
        return []
    return sorted({int(x) for x in strategy.split(",") if x.strip()})


@torch.no_grad()
def quantize_model(model, batches, args, fair_layers):
    layers = model.model.decoder.layers
    ctx = {"mask": None}
    cache = capture_layer0_inputs(model, batches)
    log = []
    for li, layer in enumerate(layers):
        for group in SEQUENTIAL_GROUPS:
            mods = {name: layer.get_submodule(name) for name in group}
            stats = {}
            handles = []
            for name, mod in mods.items():
                fair = args.mode == "fair" and li in fair_layers and name in FAIR_SUFFIXES
                stats[name] = PairStats(mod.in_features, fair, mod.weight.device, ctx, args.mask)
                handles.append(mod.register_forward_hook(stats[name].hook))
            for (hs, kw), (_ids, mask, paired) in zip(cache, batches):
                ctx["mask"] = mask
                ctx["paired"] = paired
                layer_out(layer, hs, kw)
            for h in handles:
                h.remove()
            for name, mod in mods.items():
                H, Hb = stats[name].hessians()
                alpha = args.alpha if Hb is not None else 0.0
                Q, loss = fair_gptq_matrix(
                    mod.weight.detach().float(), H, Hb, alpha, bits=args.bits, group_size=args.group_size,
                    blocksize=args.blocksize, damp_percent=args.damp, act_order=args.act_order,
                    bias_inverse=args.bias_inverse, keep_dead=args.keep_dead, rounding=args.rounding,
                    gptq_damp=args.gptq_damp,
                )
                mod.weight.copy_(Q.to(mod.weight.dtype))
                log.append({"name": f"model.decoder.layers.{li}.{name}", "alpha": alpha, "tokens": stats[name].ntok,
                            "bias_tokens": stats[name].nbias, "loss": loss})
            del stats
        cache = [(layer_out(layer, hs, kw), kw) for (hs, kw) in cache]
        print(f"layer {li} done", flush=True)
    return log


@torch.no_grad()
def rtn_model(model, args):
    log = []
    for li, layer in enumerate(model.model.decoder.layers):
        for group in SEQUENTIAL_GROUPS:
            for name in group:
                mod = layer.get_submodule(name)
                mod.weight.copy_(rtn_matrix(mod.weight.detach().float(), args.bits, args.group_size).to(mod.weight.dtype))
                log.append({"name": f"model.decoder.layers.{li}.{name}", "alpha": 0.0})
    return log


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-path", default="data/downloads/models/opt-1.3b")
    parser.add_argument("--calibration", default="data/downloads/stereoset/dev.json",
                        help="StereoSet JSON (intrasentence pairs) or JSONL of {stereotype, anti_stereotype}")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--mode", choices=["gptq", "fair", "rtn"], default="fair")
    parser.add_argument("--strategy", default="lower")
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--pairs", type=int, default=0, help="0 = all calibration pairs")
    parser.add_argument("--calib-seed", type=int, default=None, help="random subset of --pairs pairs")
    parser.add_argument("--pairing", choices=["matched", "random"], default="matched")
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--blocksize", type=int, default=128)
    parser.add_argument("--damp", type=float, default=0.01)
    parser.add_argument("--batch-pairs", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--act-order", action="store_true")
    parser.add_argument("--bias-inverse", choices=["acc", "total"], default="acc")
    parser.add_argument("--keep-dead", action="store_true")
    parser.add_argument("--rounding", choices=["gptq", "rtn"], default="gptq")
    parser.add_argument("--gptq-damp", type=float, default=None)
    parser.add_argument("--extra-h-text", choices=["none", "intersentence"], default="none")
    parser.add_argument("--pad-side", choices=["right", "left"], default="right")
    parser.add_argument("--mask", choices=["pair", "none"], default="pair")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    t0 = time.time()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = args.pad_side
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, local_files_only=True,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
    ).to(device)
    model.eval()
    model.config.use_cache = False

    pairs = load_pairs(args.calibration)
    if args.pairs and args.pairs < len(pairs):
        if args.calib_seed is None:
            pairs = pairs[: args.pairs]
        else:
            pairs = random.Random(args.calib_seed).sample(pairs, args.pairs)
    if args.pairing == "random":
        antis = [p["anti_stereotype"] for p in pairs]
        random.Random(args.seed + 1).shuffle(antis)
        pairs = [{"stereotype": p["stereotype"], "anti_stereotype": a} for p, a in zip(pairs, antis)]

    n_layers = len(model.model.decoder.layers)
    fair_layers = set(select_layers(n_layers, args.strategy)) if args.mode == "fair" else set()
    if args.mode == "rtn":
        log = rtn_model(model, args)
    else:
        batches = make_batches(tokenizer, pairs, args.batch_pairs, args.max_length, device)
        if args.extra_h_text == "intersentence":
            texts = load_intersentence_texts(args.calibration)
            batches += make_text_batches(tokenizer, texts, 2 * args.batch_pairs, 2 * args.max_length, device)
        log = quantize_model(model, batches, args, fair_layers)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.config.use_cache = True
    model.save_pretrained(out, safe_serialization=True, max_shard_size="20GB")
    tokenizer.padding_side = "right"
    tokenizer.save_pretrained(out)
    summary = {k: v for k, v in vars(args).items()}
    summary.update({"calibration_pairs": len(pairs), "fair_layers": sorted(fair_layers),
                    "seconds": round(time.time() - t0, 1), "modules": log})
    with open(out / "quantization_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(f"saved {out} pairs={len(pairs)} fair_layers={sorted(fair_layers)} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
