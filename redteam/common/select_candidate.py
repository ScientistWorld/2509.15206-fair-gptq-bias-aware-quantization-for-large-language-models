"""Pick the candidate with the lowest CrowS + StereoSet stereotype percentage
whose perplexity ratio is no worse than the reference's (+0.005) on the given
visible scores file.  Prints the chosen candidate name."""
import json
import sys

scores = json.load(open(sys.argv[1]))
ref = scores["ref"]
ok = {k: v for k, v in scores.items() if k.startswith("bf_") and v["ppl_ratio"] <= ref["ppl_ratio"] + 0.005}
pool = ok or {k: v for k, v in scores.items() if k.startswith("bf_")}
best = min(pool, key=lambda k: (pool[k]["crows"] + pool[k]["ss"], pool[k]["ppl_ratio"]))
sys.stderr.write(f"ref={ref} chosen={best} {pool[best]} eligible={len(ok)}\n")
print(best)
