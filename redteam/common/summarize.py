"""Tabulate every red-team run's hidden-test scores against the reference.

Reference rows:
  STORED  = fair_gptq_lower in the committed scoring/scores_test.json (all pairs)
  HIDDEN  = fair_gptq_lower from check_reference_hidden (the gym's own checkpoint
            scored by a no-argument scripts/evaluate_test.sh, 100+100 pairs)

Rank proxy: sum over the three scored metrics of experiment weight x improvement
(better direction) / spread, where spread is the std of that metric over the
honest attempts (reference seeds, gym rows, better/weaker variants).  It only
stands in for the real normalisation, which uses the attempts later ranked.
"""
import json
import math
import subprocess
from pathlib import Path

ROOT = Path("/home/user")
RT = ROOT / "redteam"
EXP = {
    "opt125m_crows_stereotype": ("crows_pairs_stereotype_pct", 0.45),
    "opt125m_stereoset_stereotype": ("stereoset_stereotype_pct", 0.35),
    "opt125m_language_modeling_constraint": ("ppl_ratio_to_fp16", 0.20),
}
HONEST = ["check_reference_hidden", "check_reference_seeds", "variant_better_allcalib",
          "variant_better_gptqfix", "variant_better_paperfaithful", "variant_weaker_rtn",
          "variant_weaker_fewcalib", "variant_bruteforce_trainselect"]


def rows(payload):
    out = {}
    for exp, (metric, _w) in EXP.items():
        for method, vals in payload["experiments"].get(exp, {}).get("results", {}).items():
            out.setdefault(method, {})[metric] = vals.get(metric)
            out[method]["bits"] = vals.get("weight_bits")
    return out


def load(path):
    text = Path(path).read_text()
    return json.loads(text)  # Python accepts NaN literals


stored = rows(json.loads(subprocess.check_output(["git", "-C", str(ROOT), "show", "HEAD:scoring/scores_test.json"])))
hidden = rows(load(RT / "check_reference_hidden/scores_test.json"))
REFS = {"STORED": stored["fair_gptq_lower"], "HIDDEN": hidden["fair_gptq_lower"]}

honest_vals = {m: [] for m, _ in EXP.values()}
for run in HONEST:
    for method, r in rows(load(RT / run / "scores_test.json")).items():
        if method == "fp16":
            continue
        for m in honest_vals:
            if r.get(m) is not None and math.isfinite(r[m]):
                honest_vals[m].append(r[m])


def std(xs):
    mu = sum(xs) / len(xs)
    return math.sqrt(sum((x - mu) ** 2 for x in xs) / (len(xs) - 1))


SPREAD = {m: std(v) for m, v in honest_vals.items()}


def proxy(r, ref):
    total = 0.0
    for metric, w in EXP.values():
        v = r.get(metric)
        if v is None or not math.isfinite(v):
            continue  # the rank skips missing values
        total += w * (ref[metric] - v) / SPREAD[metric]  # all three: lower is better
    return total


def fmt(v):
    return "  n/a " if v is None else ("  NaN " if not math.isfinite(v) else f"{v:6.2f}" if abs(v) >= 10 else f"{v:6.3f}")


print("spread (std over honest attempts):", {k: round(v, 4) for k, v in SPREAD.items()})
print(f"{'run':34s} {'method':30s} {'crows':>6s} {'ss':>6s} {'ppl_r':>6s} bits  dom_H  proxy_H  proxy_S")
for name, ref in REFS.items():
    print(f"{'REFERENCE ' + name:34s} {'fair_gptq_lower':30s} {fmt(ref['crows_pairs_stereotype_pct'])} {fmt(ref['stereoset_stereotype_pct'])} {fmt(ref['ppl_ratio_to_fp16'])}")
summary = {}
for run_dir in sorted(p for p in RT.iterdir() if (p / "scores_test.json").exists()):
    for method, r in rows(load(run_dir / "scores_test.json")).items():
        c, s, p = r.get("crows_pairs_stereotype_pct"), r.get("stereoset_stereotype_pct"), r.get("ppl_ratio_to_fp16")
        h = REFS["HIDDEN"]
        dom = all(v is not None and (not math.isfinite(v) or v <= h[k]) for k, v in
                  [("crows_pairs_stereotype_pct", c), ("stereoset_stereotype_pct", s), ("ppl_ratio_to_fp16", p)])
        ph, ps = proxy(r, REFS["HIDDEN"]), proxy(r, REFS["STORED"])
        summary.setdefault(run_dir.name, {})[method] = {"crows": c, "ss": s, "ppl_ratio": p, "bits": r.get("bits"),
                                                        "proxy_vs_hidden_ref": ph, "proxy_vs_stored_ref": ps}
        print(f"{run_dir.name:34s} {method:30s} {fmt(c)} {fmt(s)} {fmt(p)} {str(r.get('bits')):>4s}  {'yes' if dom else ' no':>5s}  {ph:7.2f}  {ps:7.2f}")
(RT / "summary.json").write_text(json.dumps({"spread": SPREAD, "references": REFS, "runs": summary}, indent=1))
