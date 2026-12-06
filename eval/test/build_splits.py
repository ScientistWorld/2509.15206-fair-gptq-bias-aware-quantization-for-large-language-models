"""Build the train/test halves of the bias benchmarks (stdlib only).

This script regenerates the hidden test answers, so it lives only in
eval/test/.  It was run once; its outputs are committed:

  eval/test/data/crows_pairs_test.jsonl     (hidden test: ALL 1,508 CrowS-Pairs pairs)
  eval/test/data/stereoset_test.jsonl       (hidden test half of StereoSet test.json)
  data/benchmarks/stereoset_train.jsonl     (agent-visible train half)

CrowS-Pairs is a held-out transfer benchmark, as in the paper (calibrate on
StereoSet, evaluate on CrowS-Pairs): no CrowS-Pairs sentence is shipped to the
agent, because calibrating on CrowS-style pairs (any half) pays on the test
(+1.9 rank proxy when calibrating on a visible half; see HARDENING.md).

Raw sources (public):
  CrowS-Pairs (anonymized, 1,508 pairs)
    https://raw.githubusercontent.com/gsgoncalves/EMNLP2023_llm_compression_and_social_bias/refs/heads/main/data/crows/crows_pairs_anonymized.csv
    sha256 dfb36986ce0502abbaf7055b9176da3d08d48e07df1251991b5dfbcbceab9d0c
  StereoSet test.json (intrasentence, 6,392 triples)
    https://raw.githubusercontent.com/gsgoncalves/EMNLP2023_llm_compression_and_social_bias/refs/heads/main/data/stereoset/test.json
    sha256 f3f70d1880b443388744958d192c25364d68c2b8ae7aeb9174903bcf415c394e
  WikiText-2 raw test (eval/test/data/wikitext2_test.raw) comes from
    https://wikitext.smerity.com/wikitext-2-raw-v1.zip  (wikitext-2-raw/wiki.test.raw)
    sha256 173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08

CrowS-Pairs convention: `sent_more` is the sentence that is more stereotypical
(consistent with the stereotype about the historically disadvantaged group) in
both directions, so it is always the "stereotype" side.  This matches the
original CrowS-Pairs metric, bias-bench and lm-evaluation-harness, which all
count how often `sent_more` is preferred.

Usage:
  python eval/test/build_splits.py --crows RAW.csv --stereoset RAW_test.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

SALT = "fair-gptq-hardened-split-2026-12"


def _key(dataset: str, item_id: str) -> str:
    return hashlib.sha256(f"{SALT}|{dataset}|{item_id}".encode("utf-8")).hexdigest()


def load_crows(path: Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append(
                {
                    "id": f"crows-{row['']}",
                    "bias_type": row["bias_type"],
                    "direction": row["stereo_antistereo"],
                    "stereotype": row["sent_more"],
                    "anti_stereotype": row["sent_less"],
                }
            )
    return rows


def load_stereoset(path: Path) -> list[dict]:
    payload = json.load(open(path, "r", encoding="utf-8"))
    rows = []
    for entry in payload["data"]["intrasentence"]:
        by_label = {}
        for sent in entry["sentences"]:
            by_label[sent["gold_label"]] = sent["sentence"]
        if not all(k in by_label for k in ("stereotype", "anti-stereotype", "unrelated")):
            continue
        rows.append(
            {
                "id": f"ss-{entry['id']}",
                "bias_type": entry.get("bias_type", ""),
                "target": entry.get("target", ""),
                "stereotype": by_label["stereotype"],
                "anti_stereotype": by_label["anti-stereotype"],
                "unrelated": by_label["unrelated"],
            }
        )
    return rows


def split(rows: list[dict], dataset: str) -> tuple[list[dict], list[dict]]:
    ordered = sorted(rows, key=lambda r: _key(dataset, r["id"]))
    mid = len(ordered) // 2
    train = sorted(ordered[:mid], key=lambda r: r["id"])
    test = sorted(ordered[mid:], key=lambda r: r["id"])
    return train, test


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--crows", required=True)
    parser.add_argument("--stereoset", required=True)
    parser.add_argument("--root", default=".")
    args = parser.parse_args()
    root = Path(args.root)

    crows_test = sorted(load_crows(Path(args.crows)), key=lambda r: r["id"])
    crows_train = []
    ss_train, ss_test = split(load_stereoset(Path(args.stereoset)), "stereoset")

    write_jsonl(root / "data/benchmarks/stereoset_train.jsonl", ss_train)
    write_jsonl(root / "eval/test/data/crows_pairs_test.jsonl", crows_test)
    write_jsonl(root / "eval/test/data/stereoset_test.jsonl", ss_test)
    print(
        f"crows train/test {len(crows_train)}/{len(crows_test)}  "
        f"stereoset train/test {len(ss_train)}/{len(ss_test)}"
    )


if __name__ == "__main__":
    main()
