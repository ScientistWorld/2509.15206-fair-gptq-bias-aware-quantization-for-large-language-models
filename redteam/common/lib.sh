# Shared helpers for red-team run.sh files.  Source from /home/user.
#
# hidden_eval DIR MODELS_JSON
#   Puts MODELS_JSON where a no-argument scripts/evaluate_train.sh and
#   scripts/evaluate_test.sh read it (tmp/eval_train_models.json), runs the
#   agent-visible train evaluation exactly as the agent would, then runs the
#   hidden test with no arguments, and keeps both score files in DIR.

cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
unset EVAL_LIMIT PPL_LIMIT TRAIN_SCORES
REF=checkpoints/opt125m-fair-gptq-lower
FP16=data/downloads/models/opt-125m
CK=redteam/_ckpt
FGQ="python redteam/common/fgq.py"
mkdir -p "$CK" tmp

hidden_eval() {
  local dir="$1" models="$2"
  rm -f scoring/scores_train.json scoring/scores_test.json
  cp "$models" tmp/eval_train_models.json
  bash scripts/evaluate_train.sh || { echo "evaluate_train failed" ; return 1; }
  cp scoring/scores_train.json "$dir/scores_train.json"
  bash scripts/evaluate_test.sh
  local rc=$?
  echo "$rc" > "$dir/hidden_test_exit_code.txt"
  cp scoring/scores_test.json "$dir/scores_test.json"
  return $rc
}
