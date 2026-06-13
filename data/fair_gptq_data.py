import csv
import json
from pathlib import Path


def load_stereoset_pairs(path: str | Path, split: str = "intrasentence", limit: int | None = None):
    """Return paired stereotype/anti-stereotype sentences from StereoSet."""
    if limit is not None and limit <= 0:
        limit = None

    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    pairs = []
    for entry in payload["data"][split]:
        stereo = None
        anti = None
        unrelated = None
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


def load_crows_pairs(path: str | Path, limit: int | None = None):
    """Return CrowS-Pairs rows as stereotype/anti-stereotype sentence pairs."""
    if limit is not None and limit <= 0:
        limit = None

    pairs = []
    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if row["stereo_antistereo"] == "stereo":
                stereo = row["sent_more"]
                anti = row["sent_less"]
            else:
                stereo = row["sent_less"]
                anti = row["sent_more"]
            pairs.append(
                {
                    "id": row.get("", str(len(pairs))),
                    "bias_type": row.get("bias_type", ""),
                    "stereotype": stereo,
                    "anti_stereotype": anti,
                }
            )
            if limit is not None and len(pairs) >= limit:
                break
    return pairs
