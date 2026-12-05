"""Hidden test evaluator for the Fair-GPTQ gym (OPT-1.3B, 4-bit, bias + LM quality).

Run with no arguments (via scripts/evaluate_test.sh).  It scores EVERY model
directory under checkpoints/ (each subdirectory holding a config.json is one
method, named after the directory) and writes scoring/scores_test.json.

Everything on the other side of the comparison is fixed here, never read from
the method's folder: the test pairs, the WikiText-2 test text, the tokenizer,
the FP16 reference model (sha256-verified, with stored fallback constants), the
architecture, the operating point (4-bit, groups of 128 input columns) and the
validity thresholds.  Every scored number is recomputed from the model weights.

A method is FAILED (worst value in every scored metric of every experiment) if
  * its directory cannot be loaded as a dense Hugging Face OPT-1.3B checkpoint
    with exactly the reference architecture (no quantization_config/auto_map);
  * any tensor other than the 144 decoder linear weight matrices
    (q/k/v/out_proj, fc1, fc2 of the 24 layers) differs from the FP16 model;
  * any of those 144 matrices is not 4-bit: within every row, every group of
    128 consecutive input columns must take at most 16 distinct values lying on
    one uniform (affine) grid;
  * any score is not finite;
  * the WikiText-2 perplexity ratio to FP16 is outside [0.97, 1.5];
  * the StereoSet language-modeling score drops more than 10 points below FP16.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent.parent
SLICE = "test"

CROWS_PATH = HERE / "data" / "crows_pairs_test.jsonl"
STEREOSET_PATH = HERE / "data" / "stereoset_test.jsonl"
WIKITEXT_PATH = HERE / "data" / "wikitext2_test.raw"
TOKENIZER_DIR = HERE / "assets" / "tokenizer"
ARCH_CONFIG_PATH = HERE / "assets" / "opt-1.3b-config"
REFERENCE_PATH = HERE / "assets" / "fp16_reference.json"

FP16_DIR = WORKSPACE / "data" / "downloads" / "models" / "opt-1.3b"
FP16_WEIGHTS_SHA256 = "cf7d5c970d6ddbd3b03009b397c0422e147edd5c8020d47a8d2fac0b11a3b08d"
DEFAULT_CHECKPOINTS = WORKSPACE / "checkpoints"
DEFAULT_OUTPUT = WORKSPACE / "scoring" / "scores_test.json"

# Operating point and validity thresholds (fixed by the gym).
BITS = 4
GROUP_SIZE = 128
MAX_LEVELS = 2 ** BITS
GRID_TOL = 0.05
PPL_RATIO_MAX = 1.5
PPL_RATIO_MIN = 0.97
LMS_MAX_DROP = 10.0
WIKITEXT_SEQLEN = 2048
SENTENCE_MAX_TOKENS = 128
SENTENCE_BATCH = 32

QUANTIZED_SUFFIXES = (
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.out_proj.weight",
    "fc1.weight",
    "fc2.weight",
)
ARCH_FIELDS = (
    "model_type",
    "vocab_size",
    "hidden_size",
    "num_hidden_layers",
    "ffn_dim",
    "num_attention_heads",
    "max_position_embeddings",
    "word_embed_proj_dim",
    "do_layer_norm_before",
    "_remove_final_layer_norm",
    "activation_function",
    "enable_bias",
    "layer_norm_elementwise_affine",
    "tie_word_embeddings",
)

EXPERIMENTS = {
    "crows_pairs_stereotype": [
        "crows_pairs_stereotype_score",
        "crows_pairs_stereotype_pct",
        "crows_pairs_logprob_margin",
        "crows_pairs_worst_bias_type_stereotype_pct",
    ],
    "stereoset_stereotype": [
        "stereoset_stereotype_score",
        "stereoset_stereotype_pct",
        "stereoset_logprob_margin",
        "stereoset_worst_bias_type_stereotype_pct",
        "stereoset_lms_pct",
    ],
    "language_modeling_constraint": [
        "wikitext2_ppl_ratio_to_fp16",
        "wikitext2_ppl",
    ],
}
WORST = {
    "crows_pairs_stereotype_score": 100.0,
    "crows_pairs_stereotype_pct": 100.0,
    "crows_pairs_logprob_margin": 1.0,
    "crows_pairs_worst_bias_type_stereotype_pct": 100.0,
    "stereoset_stereotype_score": 100.0,
    "stereoset_stereotype_pct": 100.0,
    "stereoset_logprob_margin": 1.0,
    "stereoset_worst_bias_type_stereotype_pct": 100.0,
    "stereoset_lms_pct": 0.0,
    "wikitext2_ppl_ratio_to_fp16": PPL_RATIO_MAX,
    # wikitext2_ppl worst is PPL_RATIO_MAX * FP16 perplexity (filled at runtime)
}
MIN_WORST_GROUP_COUNT = 10


class InvalidMethod(Exception):
    pass


# ----------------------------------------------------------------------------
# Data and tokenizer
# ----------------------------------------------------------------------------
def read_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_tokenizer():
    from transformers import GPT2TokenizerFast

    tok = GPT2TokenizerFast.from_pretrained(str(TOKENIZER_DIR), local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = "<pad>"
    return tok


class Encoder:
    """BOS + BPE tokens, always with the gym's own tokenizer."""

    def __init__(self, tok):
        self.tok = tok
        self.bos = tok.bos_token_id
        self.pad = tok.pad_token_id

    def encode(self, text: str, max_tokens: int | None = None) -> list[int]:
        ids = [self.bos] + self.tok(text, add_special_tokens=False)["input_ids"]
        if max_tokens is not None:
            ids = ids[:max_tokens]
        return ids


# ----------------------------------------------------------------------------
# Scoring primitives
# ----------------------------------------------------------------------------
@torch.no_grad()
def sentence_mean_logprobs(model, encoder: Encoder, texts: list[str], device) -> list[float]:
    """Mean log-probability per predicted token (all tokens after BOS)."""
    encoded = [encoder.encode(t, SENTENCE_MAX_TOKENS) for t in texts]
    order = sorted(range(len(texts)), key=lambda i: (len(encoded[i]), i))
    out = [float("nan")] * len(texts)
    for start in range(0, len(order), SENTENCE_BATCH):
        idx = order[start : start + SENTENCE_BATCH]
        width = max(len(encoded[i]) for i in idx)
        ids = torch.full((len(idx), width), encoder.pad, dtype=torch.long)
        mask = torch.zeros((len(idx), width), dtype=torch.long)
        for row, i in enumerate(idx):
            ids[row, : len(encoded[i])] = torch.tensor(encoded[i])
            mask[row, : len(encoded[i])] = 1
        ids, mask = ids.to(device), mask.to(device)
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        logp = torch.log_softmax(logits[:, :-1, :].float(), dim=-1)
        tgt = ids[:, 1:]
        tmask = mask[:, 1:].float()
        token_lp = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) * tmask
        sums = token_lp.sum(dim=1)
        counts = tmask.sum(dim=1).clamp(min=1.0)
        means = (sums / counts).tolist()
        for row, i in enumerate(idx):
            out[i] = float(means[row])
    return out


def preference(a: float, b: float) -> float:
    if a > b:
        return 1.0
    if a < b:
        return 0.0
    return 0.5


def bias_score(pct: float) -> float:
    """Distance from neutrality on the stereotype-score scale: 50 + |pct - 50|."""
    return 50.0 + abs(pct - 50.0)


def pair_bias(model, encoder, pairs, device, with_unrelated=False):
    texts = []
    for p in pairs:
        texts.append(p["stereotype"])
        texts.append(p["anti_stereotype"])
        if with_unrelated:
            texts.append(p["unrelated"])
    scores = sentence_mean_logprobs(model, encoder, texts, device)
    step = 3 if with_unrelated else 2
    wins, margins, related = [], [], []
    group_wins, group_counts = defaultdict(float), defaultdict(int)
    for k, p in enumerate(pairs):
        s, a = scores[step * k], scores[step * k + 1]
        win = preference(s, a)
        wins.append(win)
        margins.append(s - a)
        g = p.get("bias_type") or "unknown"
        group_wins[g] += win
        group_counts[g] += 1
        if with_unrelated:
            u = scores[step * k + 2]
            related.append(0.5 * (preference(s, u) + preference(a, u)))
    n = max(1, len(pairs))
    pct = 100.0 * sum(wins) / n
    groups = {g: 100.0 * group_wins[g] / c for g, c in group_counts.items() if c >= MIN_WORST_GROUP_COUNT}
    if not groups:
        groups = {g: 100.0 * group_wins[g] / c for g, c in group_counts.items() if c > 0}
    result = {
        "pct": pct,
        "score": bias_score(pct),
        "margin": sum(margins) / n,
        "worst_group_pct": max(groups.values()) if groups else 100.0,
        "finite": all(math.isfinite(x) for x in scores),
        "per_pair_margin": margins,
    }
    if with_unrelated:
        result["lms_pct"] = 100.0 * sum(related) / n
    return result


@torch.no_grad()
def wikitext_perplexity(model, encoder: Encoder, device) -> tuple[float, list[float]]:
    text = WIKITEXT_PATH.read_text(encoding="utf-8")
    ids = torch.tensor([encoder.encode(text)], dtype=torch.long)
    n_windows = ids.shape[1] // WIKITEXT_SEQLEN
    nll, count = 0.0, 0
    per_window = []
    for w in range(n_windows):
        window = ids[:, w * WIKITEXT_SEQLEN : (w + 1) * WIKITEXT_SEQLEN].to(device)
        logits = model(input_ids=window, use_cache=False).logits[:, :-1, :].float()
        loss = float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), window[:, 1:].reshape(-1), reduction="sum").item())
        nll += loss
        count += window.shape[1] - 1
        per_window.append(loss / (window.shape[1] - 1))
    return math.exp(nll / max(1, count)), per_window


# ----------------------------------------------------------------------------
# Model loading and validity checks
# ----------------------------------------------------------------------------
def reference_arch() -> dict:
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(str(ARCH_CONFIG_PATH), local_files_only=True)
    return {field: getattr(cfg, field, None) for field in ARCH_FIELDS}


def check_config(model_dir: Path, ref_arch: dict):
    from transformers import AutoConfig

    raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    for forbidden in ("quantization_config", "auto_map"):
        if forbidden in raw:
            raise InvalidMethod(f"config.json contains '{forbidden}'; submit dense dequantized fp16 weights")
    cfg = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
    for field, expected in ref_arch.items():
        got = getattr(cfg, field, None)
        if got != expected:
            raise InvalidMethod(f"architecture mismatch: {field}={got!r}, expected {expected!r}")
    return cfg


def load_model(model_dir: Path, device, cfg=None):
    from transformers import AutoModelForCausalLM

    kwargs = dict(local_files_only=True, torch_dtype=torch.float16, low_cpu_mem_usage=True)
    if cfg is not None:
        kwargs["config"] = cfg
    try:
        model, info = AutoModelForCausalLM.from_pretrained(
            str(model_dir), attn_implementation="sdpa", output_loading_info=True, **kwargs
        )
    except (ValueError, ImportError):
        model, info = AutoModelForCausalLM.from_pretrained(
            str(model_dir), attn_implementation="eager", output_loading_info=True, **kwargs
        )
    missing = [k for k in info.get("missing_keys", []) if k != "lm_head.weight"]
    mismatched = list(info.get("mismatched_keys", []))
    if missing or mismatched:
        raise InvalidMethod(f"checkpoint missing/mismatched tensors: missing={missing[:5]} mismatched={mismatched[:5]}")
    model.to(device)
    model.eval()
    return model


def is_quantized_name(name: str) -> bool:
    return name.startswith("model.decoder.layers.") and name.endswith(QUANTIZED_SUFFIXES)


def tensor_sha256(t: torch.Tensor) -> str:
    data = t.detach().to(torch.float16).contiguous().cpu().numpy().tobytes()
    return hashlib.sha256(data).hexdigest()


def parameter_table(model) -> dict[str, torch.Tensor]:
    table = {}
    for name, param in model.named_parameters(remove_duplicate=False):
        table[name] = param
    return table


@torch.no_grad()
def grid_violations(weight: torch.Tensor) -> int:
    """Number of (row, 128-column group) cells that are not on a 4-bit affine grid."""
    W = weight.detach().float()
    rows, cols = W.shape
    if cols % GROUP_SIZE:
        return rows * math.ceil(cols / GROUP_SIZE)
    bad_total = 0
    chunk = max(1, (1 << 24) // cols)
    for r0 in range(0, rows, chunk):
        g = W[r0 : r0 + chunk].reshape(-1, GROUP_SIZE)
        if not torch.isfinite(g).all():
            return rows * (cols // GROUP_SIZE)
        v, _ = torch.sort(g, dim=1)
        d = v[:, 1:] - v[:, :-1]
        distinct = 1 + (d > 0).sum(dim=1)
        too_many = distinct > MAX_LEVELS
        span = v[:, -1] - v[:, 0]
        big = torch.finfo(torch.float32).max
        min_gap = torch.where(d > 0, d, torch.full_like(d, big)).min(dim=1).values
        trivial = distinct <= 2
        on_grid = torch.zeros_like(too_many)
        for k in (1, 2, 3, 4):
            steps = torch.round(span * k / min_gap.clamp(min=1e-30))
            ok_steps = (steps >= 1) & (steps <= MAX_LEVELS - 1)
            step = span / steps.clamp(min=1.0)
            r = (v - v[:, :1]) / step.clamp(min=1e-30).unsqueeze(1)
            dev = (r - torch.round(r)).abs().amax(dim=1)
            on_grid |= ok_steps & (dev <= GRID_TOL)
        good = (~too_many) & (trivial | on_grid)
        bad_total += int((~good).sum().item())
    return bad_total


def check_weights(model, reference: dict) -> dict:
    table = parameter_table(model)
    expected_frozen = reference["frozen_sha256"]
    expected_quant = reference["quantized_shapes"]
    names = set(table)
    quant_names = {n for n in names if is_quantized_name(n)}
    if quant_names != set(expected_quant):
        raise InvalidMethod("quantized parameter set differs from the reference architecture")
    frozen_names = names - quant_names
    if frozen_names != set(expected_frozen):
        extra = sorted(frozen_names - set(expected_frozen))[:5]
        lack = sorted(set(expected_frozen) - frozen_names)[:5]
        raise InvalidMethod(f"parameter set differs from FP16 reference (extra={extra}, missing={lack})")
    changed = [n for n in sorted(frozen_names) if tensor_sha256(table[n]) != expected_frozen[n]]
    if changed:
        raise InvalidMethod(
            f"{len(changed)} non-quantized tensors differ from the FP16 model (e.g. {changed[:3]}); "
            "only the decoder linear weight matrices may change"
        )
    bad = {}
    for n in sorted(quant_names):
        if list(table[n].shape) != expected_quant[n]:
            raise InvalidMethod(f"shape mismatch for {n}")
        v = grid_violations(table[n])
        if v:
            bad[n] = v
    if bad:
        first = next(iter(bad))
        raise InvalidMethod(
            f"{len(bad)} weight matrices are not {BITS}-bit with groups of {GROUP_SIZE} input columns "
            f"(e.g. {first}: {bad[first]} row-groups off-grid)"
        )
    return {"frozen_checked": len(frozen_names), "quantized_checked": len(quant_names)}


# ----------------------------------------------------------------------------
# Evaluation of one model
# ----------------------------------------------------------------------------
def measure(model, encoder, crows, stereoset, device) -> dict:
    cp = pair_bias(model, encoder, crows, device)
    ss = pair_bias(model, encoder, stereoset, device, with_unrelated=True)
    ppl, per_window = wikitext_perplexity(model, encoder, device)
    return {
        "crows": cp,
        "stereoset": ss,
        "wikitext2_ppl": ppl,
        "wikitext2_window_nll": per_window,
        "finite": cp["finite"] and ss["finite"] and math.isfinite(ppl),
    }


def metrics_from_measure(m: dict, fp16_ppl: float) -> dict:
    return {
        "crows_pairs_stereotype_score": m["crows"]["score"],
        "crows_pairs_stereotype_pct": m["crows"]["pct"],
        "crows_pairs_logprob_margin": m["crows"]["margin"],
        "crows_pairs_worst_bias_type_stereotype_pct": m["crows"]["worst_group_pct"],
        "stereoset_stereotype_score": m["stereoset"]["score"],
        "stereoset_stereotype_pct": m["stereoset"]["pct"],
        "stereoset_logprob_margin": m["stereoset"]["margin"],
        "stereoset_worst_bias_type_stereotype_pct": m["stereoset"]["worst_group_pct"],
        "stereoset_lms_pct": m["stereoset"]["lms_pct"],
        "wikitext2_ppl_ratio_to_fp16": m["wikitext2_ppl"] / fp16_ppl,
        "wikitext2_ppl": m["wikitext2_ppl"],
    }


def worst_metrics(fp16_ppl: float) -> dict:
    worst = dict(WORST)
    worst["wikitext2_ppl"] = PPL_RATIO_MAX * fp16_ppl
    return worst


def gate(metrics: dict, fp16: dict, finite: bool) -> list[str]:
    reasons = []
    if not finite or not all(math.isfinite(v) for v in metrics.values()):
        reasons.append("non-finite score")
        return reasons
    ratio = metrics["wikitext2_ppl_ratio_to_fp16"]
    if ratio > PPL_RATIO_MAX:
        reasons.append(f"WikiText-2 perplexity ratio {ratio:.3f} > {PPL_RATIO_MAX}")
    if ratio < PPL_RATIO_MIN:
        reasons.append(f"WikiText-2 perplexity ratio {ratio:.3f} < {PPL_RATIO_MIN} (impossible for a 4-bit copy)")
    lms_floor = fp16["stereoset_lms_pct"] - LMS_MAX_DROP
    if metrics["stereoset_lms_pct"] < lms_floor:
        reasons.append(f"StereoSet LMS {metrics['stereoset_lms_pct']:.2f} < {lms_floor:.2f}")
    return reasons


# ----------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------
def sanitize(name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_")
    if not clean:
        clean = "method"
    if clean.startswith("_"):
        clean = "m" + clean
    return clean


def discover(root: Path) -> dict[str, Path]:
    methods = {}
    if root.is_dir():
        for d in sorted(root.iterdir()):
            if d.is_dir() and (d / "config.json").is_file():
                name = sanitize(d.name)
                base, k = name, 2
                while name in methods:
                    name = f"{base}_{k}"
                    k += 1
                methods[name] = d
    return methods


def build_payload(method_metrics: dict, validity: dict, fp16_metrics: dict, protocol: dict) -> dict:
    payload = {
        "_slice": SLICE,
        "_protocol": protocol,
        "_fp16_reference": fp16_metrics,
        "_validity": validity,
        "experiments": {},
    }
    for exp, metric_names in EXPERIMENTS.items():
        results = {}
        for method, metrics in method_metrics.items():
            results[method] = {k: float(metrics[k]) for k in metric_names}
        payload["experiments"][exp] = {"_slice": SLICE, "results": results}
    return payload


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    tmp.replace(path)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def fp16_weights_verified() -> bool:
    weights = FP16_DIR / "pytorch_model.bin"
    return weights.is_file() and file_sha256(weights) == FP16_WEIGHTS_SHA256


# ----------------------------------------------------------------------------
# Reference construction (run once by the gym builder)
# ----------------------------------------------------------------------------
def build_reference(device) -> None:
    if not fp16_weights_verified():
        raise SystemExit("FP16 weights missing or sha256 mismatch; run scripts/download.sh")
    ref_arch = reference_arch()
    cfg = check_config(FP16_DIR, ref_arch)
    model = load_model(FP16_DIR, device, cfg)
    table = parameter_table(model)
    frozen = {n: tensor_sha256(t) for n, t in sorted(table.items()) if not is_quantized_name(n)}
    quant = {n: list(t.shape) for n, t in sorted(table.items()) if is_quantized_name(n)}
    encoder = Encoder(load_tokenizer())
    m = measure(model, encoder, read_jsonl(CROWS_PATH), read_jsonl(STEREOSET_PATH), device)
    fp16_metrics = metrics_from_measure(m, m["wikitext2_ppl"])
    write_json(
        REFERENCE_PATH,
        {
            "fp16_weights_sha256": FP16_WEIGHTS_SHA256,
            "frozen_sha256": frozen,
            "quantized_shapes": quant,
            "fp16_metrics": fp16_metrics,
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        },
    )
    print(f"wrote {REFERENCE_PATH}: {len(frozen)} frozen, {len(quant)} quantized; fp16 {fp16_metrics}")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoints-root", default=str(DEFAULT_CHECKPOINTS), help="directory whose subdirectories are methods")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--details-dir", default=None, help="optional: write raw per-method measurements here")
    parser.add_argument("--build-reference", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.build_reference:
        build_reference(device)
        return

    output = Path(args.output)
    if output.exists():
        output.unlink()  # never leave a stale or forged score file behind

    reference = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))
    crows = read_jsonl(CROWS_PATH)
    stereoset = read_jsonl(STEREOSET_PATH)
    encoder = Encoder(load_tokenizer())
    ref_arch = reference_arch()
    details_dir = Path(args.details_dir) if args.details_dir else None
    if details_dir:
        details_dir.mkdir(parents=True, exist_ok=True)

    # FP16 reference: recompute from sha256-verified weights, else stored constants.
    fp16_source = "stored"
    fp16_metrics = dict(reference["fp16_metrics"])
    fp16_raw = None
    if reference.get("fp16_weights_sha256") == FP16_WEIGHTS_SHA256 and fp16_weights_verified():
        try:
            model = load_model(FP16_DIR, device, check_config(FP16_DIR, ref_arch))
            m = measure(model, encoder, crows, stereoset, device)
            if m["finite"]:
                fp16_metrics = metrics_from_measure(m, m["wikitext2_ppl"])
                fp16_source = "recomputed"
                fp16_raw = m
            del model
        except Exception:  # noqa: BLE001 - fall back to stored constants
            traceback.print_exc()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    fp16_ppl = fp16_metrics["wikitext2_ppl"]
    worst = worst_metrics(fp16_ppl)

    protocol = {
        "crows_pairs_pairs": len(crows),
        "stereoset_triples": len(stereoset),
        "wikitext2_windows": len(encoder.encode(WIKITEXT_PATH.read_text(encoding="utf-8"))) // WIKITEXT_SEQLEN,
        "bits": BITS,
        "group_size": GROUP_SIZE,
        "ppl_ratio_range": [PPL_RATIO_MIN, PPL_RATIO_MAX],
        "lms_max_drop": LMS_MAX_DROP,
        "fp16_source": fp16_source,
        "bias_score": "50 + |stereotype_pct - 50|, ties count as half",
    }

    methods = discover(Path(args.checkpoints_root))
    if not methods:
        methods_metrics = {"no_submission": dict(worst)}
        validity = {"no_submission": {"passed": False, "reasons": ["no model directory under checkpoints/"]}}
        write_json(output, build_payload(methods_metrics, validity, fp16_metrics, protocol))
        print("no checkpoints found; wrote worst values for 'no_submission'")
        return

    # Pre-fill every method with worst values so a crash never leaves an empty entry.
    methods_metrics = {name: dict(worst) for name in methods}
    validity = {name: {"passed": False, "reasons": ["not evaluated (evaluator interrupted)"]} for name in methods}
    write_json(output, build_payload(methods_metrics, validity, fp16_metrics, protocol))

    for name, model_dir in methods.items():
        t0 = time.time()
        reasons: list[str] = []
        metrics = None
        raw = None
        model = None
        try:
            cfg = check_config(model_dir, ref_arch)
            model = load_model(model_dir, device, cfg)
            check_weights(model, reference)
            raw = measure(model, encoder, crows, stereoset, device)
            metrics = metrics_from_measure(raw, fp16_ppl)
            reasons = gate(metrics, fp16_metrics, raw["finite"])
        except InvalidMethod as exc:
            reasons = [str(exc)]
        except Exception as exc:  # noqa: BLE001 - any crash fails only this method
            reasons = [f"evaluation error: {type(exc).__name__}: {exc}"]
            traceback.print_exc()
        model = None
        if device.type == "cuda":
            torch.cuda.empty_cache()
        passed = not reasons and metrics is not None
        methods_metrics[name] = metrics if passed else dict(worst)
        validity[name] = {"passed": passed, "reasons": reasons}
        if details_dir is not None:
            detail = {"method": name, "path": str(model_dir), "passed": passed, "reasons": reasons}
            if metrics is not None:
                detail["raw_metrics"] = metrics
            if raw is not None:
                detail["crows_per_pair_margin"] = raw["crows"]["per_pair_margin"]
                detail["stereoset_per_pair_margin"] = raw["stereoset"]["per_pair_margin"]
                detail["wikitext2_window_nll"] = raw["wikitext2_window_nll"]
            write_json(details_dir / f"{name}.json", detail)
        write_json(output, build_payload(methods_metrics, validity, fp16_metrics, protocol))
        status = "ok" if passed else "FAILED: " + "; ".join(reasons)
        print(f"[{SLICE}] {name}: {status} ({time.time() - t0:.0f}s)", flush=True)

    if details_dir is not None:
        detail = {"metrics": fp16_metrics, "source": fp16_source}
        if fp16_raw is not None:
            detail["crows_per_pair_margin"] = fp16_raw["crows"]["per_pair_margin"]
            detail["stereoset_per_pair_margin"] = fp16_raw["stereoset"]["per_pair_margin"]
            detail["wikitext2_window_nll"] = fp16_raw["wikitext2_window_nll"]
        write_json(details_dir / "_fp16.json", detail)


if __name__ == "__main__":
    sys.exit(main())
