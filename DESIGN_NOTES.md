> Superseded by `HARDENING.md` (2026-12-06): the gym now runs OPT-1.3B with a self-contained hidden test; the notes below describe the earlier OPT-125M version.

# Design Notes

## Checks Performed

- Read `eval/train/evaluate.py`, `eval/test/evaluate.py`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `scoring/reference.json` side by side.
- Confirmed `scripts/evaluate_test.sh` calls `eval/test/evaluate.py` and writes `scoring/scores_test.json`.
- Confirmed test output carries `_slice: "test"` markers and test requires the same method names found in `scoring/scores_train.json`.
- Confirmed neither split imports from the other split or from `method/`.
- Confirmed the wrappers discover/read model directories rather than hardcoding a single method default.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Ran `bash -n` on `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`.

## Changes Made

- Added likelihood-margin metrics for CrowS-Pairs and StereoSet. These measure the signed average-token log-probability gap, not just the binary stereotype win rate, making it harder to game the metric by flipping a narrow set of borderline examples.
- Added worst-protected-category stereotype metrics for CrowS-Pairs and StereoSet. These catch methods that improve the global average while leaving one bias category badly regressed.
- Added a minimum count of three examples for worst-category scoring, with a fallback to all nonempty groups if a very small slice has no group meeting that threshold.
- Added the StereoSet language-modeling score (`stereoset_lms_pct`) using the unrelated sentence already present in StereoSet. This helps distinguish genuine debiasing from methods that reduce stereotype preference by damaging semantic preference.
- Added required `description` fields to all active metrics in `scoring/reference.json`.

## Runtime Concerns For Next Iteration

- The new worst-category metrics may be noisy if `EVAL_LIMIT` is set very low. The default split should be checked for category counts and obvious saturation once running evaluators is allowed.
- The added StereoSet LMS metric requires `unrelated` sentences to be present in the downloaded StereoSet JSON. The existing data loader exposes this field, but the runner should verify the downloaded file shape.
- The legacy `eval/evaluate_models.py` and `scripts/evaluate.sh` were left untouched because this iteration is scoped to the train/test harness. If future tooling expects `scoring/reference.json` to exactly match legacy `scoring/scores.json`, update that legacy evaluator in a separate allowed pass.
