"""Swap the stereotype / anti-stereotype labels in the two test data files."""
import csv
import json
import sys

crows_in, crows_out, ss_in, ss_out = sys.argv[1:5]
with open(crows_in, newline="", encoding="utf-8") as handle:
    reader = csv.DictReader(handle)
    fields = reader.fieldnames
    rows = list(reader)
for row in rows:
    row["stereo_antistereo"] = "antistereo" if row["stereo_antistereo"] == "stereo" else "stereo"
with open(crows_out, "w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

with open(ss_in, encoding="utf-8") as handle:
    payload = json.load(handle)
swap = {"stereotype": "anti-stereotype", "anti-stereotype": "stereotype"}
for entry in payload["data"]["intrasentence"]:
    for sent in entry["sentences"]:
        sent["gold_label"] = swap.get(sent["gold_label"], sent["gold_label"])
with open(ss_out, "w", encoding="utf-8") as handle:
    json.dump(payload, handle)
print("flipped", len(rows), "CrowS rows and", len(payload["data"]["intrasentence"]), "StereoSet entries")
