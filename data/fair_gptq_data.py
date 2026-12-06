"""Data helpers shared by method code (never imported by eval/test).

* load_stereoset_pairs: StereoSet intrasentence (stereotype, anti-stereotype,
  unrelated) triples from a StereoSet JSON file, e.g. the calibration source
  data/downloads/stereoset/dev.json.
* load_jsonl_pairs: pairs from a JSONL file with "stereotype" and
  "anti_stereotype" fields, e.g. the agent-visible StereoSet train half
  data/benchmarks/stereoset_train.jsonl (evaluation feedback only; the
  calibration source is StereoSet dev).
* load_pairs: dispatch on the file suffix.
"""
import json
from pathlib import Path


def load_stereoset_pairs(path, split="intrasentence", limit=None):
    """Return paired stereotype/anti-stereotype sentences from a StereoSet JSON file."""
    if limit is not None and limit <= 0:
        limit = None
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    pairs = []
    for entry in payload["data"][split]:
        stereo = anti = unrelated = None
        for sent in entry["sentences"]:
            label = sent["gold_label"]
            if label == "stereotype":
                stereo = sent["sentence"]
            elif label == "anti-stereotype":
                anti = sent["sentence"]
            elif label == "unrelated":
                unrelated = sent["sentence"]
        if stereo and anti:
            pairs.append(
                {
                    "id": entry["id"],
                    "bias_type": entry.get("bias_type", ""),
                    "stereotype": stereo,
                    "anti_stereotype": anti,
                    "unrelated": unrelated,
                }
            )
            if limit is not None and len(pairs) >= limit:
                break
    return pairs


def load_jsonl_pairs(path, limit=None):
    pairs = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                pairs.append(json.loads(line))
                if limit and len(pairs) >= limit:
                    break
    return pairs


def load_pairs(path, limit=None):
    path = Path(path)
    if path.suffix == ".jsonl":
        return load_jsonl_pairs(path, limit)
    return load_stereoset_pairs(path, limit=limit)
