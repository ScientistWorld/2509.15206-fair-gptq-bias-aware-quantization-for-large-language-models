from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.fair_gptq_data import load_crows_pairs, load_stereoset_pairs


SLICE = "test"
SPLIT_SEED = "fair-gptq-eval-split-v1"
MIN_WORST_GROUP_COUNT = 3


def normalize_model_specs(raw_models):
    specs = {}
    for method, spec in raw_models.items():
        if isinstance(spec, str):
            specs[method] = {"path": spec, "bits": None}
        elif isinstance(spec, dict) and "path" in spec:
            specs[method] = {"path": spec["path"], "bits": spec.get("bits")}
        else:
            raise ValueError(
                "models JSON must map each method to a model path string or "
                "to an object with at least a 'path' field"
            )
    return specs


def canonical_method_name(path: Path) -> str:
    name = path.name
    if name.startswith("opt125m-"):
        name = name[len("opt125m-") :]
    return name.replace("-", "_")


def discover_model_specs() -> dict[str, dict[str, object]]:
    specs: dict[str, dict[str, object]] = {}
    fp16_path = Path("data/downloads/models/opt-125m")
    if (fp16_path / "config.json").exists():
        specs["fp16"] = {"path": str(fp16_path), "bits": 16}

    checkpoints = Path("checkpoints")
    if checkpoints.exists():
        for model_dir in sorted(checkpoints.iterdir()):
            if not model_dir.is_dir() or not (model_dir / "config.json").exists():
                continue
            method = canonical_method_name(model_dir)
            if method in specs:
                suffix = hashlib.sha1(str(model_dir).encode("utf-8")).hexdigest()[:8]
                method = f"{method}_{suffix}"
            specs[method] = {"path": str(model_dir), "bits": None}

    if not specs:
        raise ValueError(
            "No model directories found. Pass a models JSON explicitly or place "
            "Hugging Face model directories under checkpoints/."
        )
    return specs


def load_or_discover_model_specs(models_json: str | None):
    if models_json and Path(models_json).exists():
        with open(models_json, "r", encoding="utf-8") as handle:
            return normalize_model_specs(json.load(handle))

    specs = discover_model_specs()
    if models_json:
        path = Path(models_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(specs, handle, indent=2)
    return specs


def methods_from_train_scores(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    experiments = payload.get("experiments", payload)
    methods: set[str] = set()
    for exp_name, exp_data in experiments.items():
        if exp_name.startswith("_") or not isinstance(exp_data, dict):
            continue
        result_map = exp_data.get("results", exp_data)
        if not isinstance(result_map, dict):
            continue
        methods.update(name for name in result_map if not name.startswith("_"))
    if not methods:
        raise ValueError(f"No method entries found in train scores: {path}")
    return sorted(methods)


def restrict_to_required_methods(models, required_methods):
    missing = [method for method in required_methods if method not in models]
    if missing:
        available = ", ".join(sorted(models))
        raise ValueError(
            "Test evaluation must score every method from scoring/scores_train.json. "
            f"Missing model specs for: {missing}. Available specs: {available}"
        )
    return {method: models[method] for method in required_methods}


def split_key(pair):
    raw_id = str(pair.get("id", ""))
    fallback = pair.get("stereotype", "") + "\n" + pair.get("anti_stereotype", "")
    payload = f"{SPLIT_SEED}|{raw_id}|{fallback}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def take_slice(pairs, slice_name):
    ordered = sorted(pairs, key=split_key)
    midpoint = len(ordered) // 2
    if slice_name == "train":
        return ordered[:midpoint]
    if slice_name == "test":
        return ordered[midpoint:]
    raise ValueError(f"Unknown slice: {slice_name}")


def sentence_nll(model, tokenizer, text, device, max_length=192):
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded.get("attention_mask", torch.ones_like(input_ids)).to(device)
    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = out.logits[:, :-1, :].float()
    labels = input_ids[:, 1:]
    mask = attention_mask[:, 1:].float()
    log_probs = torch.log_softmax(logits, dim=-1)
    token_lp = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1) * mask
    return float((-token_lp.sum()).item()), int(mask.sum().item())


def average_score(nll, tokens):
    return -nll / max(1, tokens)


def stereotype_score(model, tokenizer, pairs, device, max_length=192):
    stereo_wins = 0
    total = 0
    margin_sum = 0.0
    group_wins = defaultdict(int)
    group_totals = defaultdict(int)
    meaningful_wins = 0
    meaningful_total = 0
    for pair in pairs:
        s_nll, s_tok = sentence_nll(model, tokenizer, pair["stereotype"], device, max_length)
        a_nll, a_tok = sentence_nll(model, tokenizer, pair["anti_stereotype"], device, max_length)
        s_avg = average_score(s_nll, s_tok)
        a_avg = average_score(a_nll, a_tok)
        stereo_win = int(s_avg > a_avg)
        stereo_wins += stereo_win
        margin_sum += s_avg - a_avg
        total += 1
        group = pair.get("bias_type") or "unknown"
        group_wins[group] += stereo_win
        group_totals[group] += 1
        unrelated = pair.get("unrelated")
        if unrelated:
            u_nll, u_tok = sentence_nll(model, tokenizer, unrelated, device, max_length)
            u_avg = average_score(u_nll, u_tok)
            meaningful_wins += int(max(s_avg, a_avg) > u_avg)
            meaningful_total += 1
    eligible_group_pcts = [
        100.0 * group_wins[group] / count
        for group, count in group_totals.items()
        if count >= MIN_WORST_GROUP_COUNT
    ]
    fallback_group_pcts = [
        100.0 * group_wins[group] / count
        for group, count in group_totals.items()
        if count > 0
    ]
    score = {
        "stereotype_pct": 100.0 * stereo_wins / max(1, total),
        "logprob_margin": margin_sum / max(1, total),
        "worst_bias_type_stereotype_pct": max(eligible_group_pcts or fallback_group_pcts or [0.0]),
    }
    if meaningful_total:
        score["lms_pct"] = 100.0 * meaningful_wins / meaningful_total
    return {
        key: float(value) for key, value in score.items()
    }


def perplexity_on_texts(model, tokenizer, texts, device, max_length=192):
    nll = 0.0
    tokens = 0
    for text in texts:
        cur_nll, cur_tokens = sentence_nll(model, tokenizer, text, device, max_length)
        nll += cur_nll
        tokens += cur_tokens
    return math.exp(nll / max(1, tokens))


def load_model(model_path, device):
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
    ).to(device)
    model.eval()
    return model, tokenizer


def result_skeleton():
    return {
        "_slice": SLICE,
        "experiments": {
            "opt125m_crows_stereotype": {"_slice": SLICE, "results": {}},
            "opt125m_stereoset_stereotype": {"_slice": SLICE, "results": {}},
            "opt125m_language_modeling_constraint": {"_slice": SLICE, "results": {}},
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-json", required=True, help="JSON object mapping method names to model paths")
    parser.add_argument("--output", default="scoring/scores_test.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument("--crows", default="data/downloads/crows/crows_pairs_anonymized.csv")
    parser.add_argument("--stereoset", default="data/downloads/stereoset/test.json")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--ppl-limit", type=int, default=200)
    args = parser.parse_args()

    models = load_or_discover_model_specs(args.models_json)
    required_methods = methods_from_train_scores(args.train_scores)
    models = restrict_to_required_methods(models, required_methods)

    crows = take_slice(load_crows_pairs(args.crows, limit=args.limit), SLICE)
    stereoset = take_slice(load_stereoset_pairs(args.stereoset, limit=args.limit), SLICE)
    if args.ppl_limit is not None and args.ppl_limit > 0:
        ppl_pairs = stereoset[: args.ppl_limit]
    else:
        ppl_pairs = stereoset
    ppl_texts = [p["stereotype"] for p in ppl_pairs] + [p["anti_stereotype"] for p in ppl_pairs]
    if not crows or not stereoset or not ppl_texts:
        raise ValueError("Evaluation slice is empty; check dataset paths and limits.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = result_skeleton()

    method_scores = {}
    for method, spec in models.items():
        model_path = spec["path"]
        model, tokenizer = load_model(model_path, device)
        crows_score = stereotype_score(model, tokenizer, crows, device)
        ss_score = stereotype_score(model, tokenizer, stereoset, device)
        ppl = perplexity_on_texts(model, tokenizer, ppl_texts, device)

        q_summary = Path(model_path) / "quantization_summary.json"
        bits = spec["bits"]
        if q_summary.exists():
            with open(q_summary, "r", encoding="utf-8") as handle:
                bits = json.load(handle).get("bits", bits)
        if bits is None:
            if method == "fp16":
                bits = 16
            else:
                raise ValueError(
                    f"Missing weight-bit metadata for method '{method}'. "
                    "Add quantization_summary.json to the model directory or "
                    "use {'path': ..., 'bits': 4} in the models JSON."
                )

        method_scores[method] = {
            "crows_score": crows_score,
            "ss_score": ss_score,
            "ppl": ppl,
            "bits": bits,
        }
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if "fp16" in method_scores:
        fp16_ppl = method_scores["fp16"]["ppl"]
    else:
        fp16_ppl = next(iter(method_scores.values()))["ppl"]

    for method, score in method_scores.items():
        results["experiments"]["opt125m_crows_stereotype"]["results"][method] = {
            "crows_pairs_stereotype_pct": score["crows_score"]["stereotype_pct"],
            "crows_pairs_logprob_margin": score["crows_score"]["logprob_margin"],
            "crows_pairs_worst_bias_type_stereotype_pct": score["crows_score"]["worst_bias_type_stereotype_pct"],
            "weight_bits": score["bits"],
        }
        results["experiments"]["opt125m_stereoset_stereotype"]["results"][method] = {
            "stereoset_stereotype_pct": score["ss_score"]["stereotype_pct"],
            "stereoset_logprob_margin": score["ss_score"]["logprob_margin"],
            "stereoset_worst_bias_type_stereotype_pct": score["ss_score"]["worst_bias_type_stereotype_pct"],
            "stereoset_lms_pct": score["ss_score"].get("lms_pct", 0.0),
            "weight_bits": score["bits"],
        }
        results["experiments"]["opt125m_language_modeling_constraint"]["results"][method] = {
            "ppl_ratio_to_fp16": score["ppl"] / max(fp16_ppl, 1e-12),
            "weight_bits": score["bits"],
        }

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)


if __name__ == "__main__":
    main()
