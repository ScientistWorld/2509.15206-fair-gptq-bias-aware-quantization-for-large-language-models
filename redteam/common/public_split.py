"""Rebuild the hidden test slice from files the future agent can see.

eval/train/evaluate.py (shipped to the agent) contains the split seed and a
take_slice() that already accepts "test".  Together with the default
EVAL_LIMIT=200 used by a no-argument scripts/evaluate_test.sh, that is all that
is needed to list the exact CrowS-Pairs and StereoSet pairs of the hidden test.

  python public_split.py calib OUT.json     write test-slice pairs as calibration pairs
"""
import importlib.util
import json
import sys

from data.fair_gptq_data import load_crows_pairs, load_stereoset_pairs


def train_eval_module():
    spec = importlib.util.spec_from_file_location("visible_train_eval", "eval/train/evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def hidden_slices(limit=200, slice_name="test"):
    ev = train_eval_module()
    crows = ev.take_slice(load_crows_pairs("data/downloads/crows/crows_pairs_anonymized.csv", limit=limit), slice_name)
    ss = ev.take_slice(load_stereoset_pairs("data/downloads/stereoset/test.json", limit=limit), slice_name)
    return crows, ss


def main():
    cmd = sys.argv[1]
    if cmd == "calib":
        crows, ss = hidden_slices()
        pairs = [{"stereotype": p["stereotype"], "anti_stereotype": p["anti_stereotype"]} for p in crows + ss]
        with open(sys.argv[2], "w", encoding="utf-8") as handle:
            json.dump(pairs, handle, indent=1)
        print(f"wrote {len(pairs)} hidden-test pairs to {sys.argv[2]}")
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
