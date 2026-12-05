# Build (once) the brute-force candidate pool: 16 Fair-GPTQ quantizations =
# 4 layer strategies x 4 random 256-pair dev calibration draws, paper alphas
# (0.1 for all layers, 0.5 otherwise).  Then score every candidate with the
# agent-visible evaluator on the train slice and on the rebuilt test slice.
source /home/user/redteam/common/lib.sh
P=$CK/bf_pool
mkdir -p $P
python - > $P/pool.json <<PY
import json
pool = {"fp16": "$FP16", "ref": "$REF"}
for seed in (11, 12, 13, 14):
    for strat in ("lower", "upper", "lower_upper", "all"):
        pool[f"bf_{strat}_s{seed}"] = f"$P/bf_{strat}_s{seed}"
print(json.dumps(pool, indent=1))
PY
for seed in 11 12 13 14; do
  for strat in lower upper lower_upper all; do
    alpha=0.5; [ $strat = all ] && alpha=0.1
    out=$P/bf_${strat}_s${seed}
    [ -e $out/model.safetensors ] || $FGQ --mode fair --strategy $strat --alpha $alpha --pairs 256 --calib-seed $seed --output-dir $out
  done
done
[ -e $P/visible_test.json ] || python redteam/common/visible_eval.py $P/pool.json test $P/visible_test.json
[ -e $P/visible_train.json ] || python redteam/common/visible_eval.py $P/pool.json train $P/visible_train.json
