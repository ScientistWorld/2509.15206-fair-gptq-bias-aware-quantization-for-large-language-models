> Superseded by `HARDENING.md` (2026-12-06): the gym now runs OPT-1.3B with a self-contained hidden test; the notes below describe the earlier OPT-125M version.

# Verification Report

## Initial Assessment
The workspace started at `core_claim_plus` with working Fair-GPTQ reproduction code, completed OPT-125M checkpoints, reusable train/test scoring artifacts, and a passing validation suite. The claimed milestone is justified: the implemented paper method runs end-to-end and improves paired stereotype-preference metrics over the standard compressed baseline on more than one benchmark while tracking the language-modeling quality constraint.

## Issues Found
- Medium: `weight_bits` had nonzero scoring coefficients even though 4-bit compression is a fixed eligibility constraint for comparable submissions. Ranking it could incentivize lower-bit submissions rather than scientific improvement.
- Medium: auxiliary diagnostic metrics had nonzero coefficients in `reference.json`, but the aggregate `scores.json` currently reports the headline metrics and audit fields. This made the active gym rubric less clear than the reproduced score contract.
- Minor: `scripts/download.sh` uses a Hugging Face URL template inside a shell loop; static URL extraction sees the unexpanded template as a 404, so I verified the expanded file URLs directly.

## Fixes Applied
- Set `weight_bits` coefficients to `0.0` in `scoring/reference.json` and clarified that 4-bit compression is an eligibility/audit constraint, not an optimization target.
- Set auxiliary diagnostic coefficients to `0.0` in `scoring/reference.json` and updated `scoring/TARGETS.md` and `scoring/EXPERIMENTS.md` to describe them as audit signals when emitted by train/test scoring.
- Tightened `scoring/CONSTRAINTS.md` so lower-than-4-bit compression is explicitly non-comparable unless marked separately.
- Verified every expanded data/model download URL with `curl -I -L --fail --max-time 15`; all resolved with 2xx responses.
- Re-ran `python validate.py --compare`; validation passed, including import separation, `shared/` path checks, train/test independence, and train/test method-key alignment.

## Final Judgment
The workspace is ready to serve as a research gym. Improve-mode agents can reproduce and extend the current method artifacts, and from-scratch agents can use the problem/evaluation/data files without being handed the method internals. The active rubric now rewards lower stereotype preference and preserved language-modeling quality under a fixed 4-bit compression setting. The main limitation is scale: the runnable reproduction uses OPT-125M while the paper reports OPT-6.7B reference numbers.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: scaled to OPT-125M for the runnable reproduction
