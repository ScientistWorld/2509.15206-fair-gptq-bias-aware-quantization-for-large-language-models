#!/bin/bash
# Job driver: runs every red-team run.sh in turn (resumable via DONE markers),
# then restores every gym file the runs touch.
cd /home/user
mkdir -p redteam/_work
for f in scoring/scores_train.json scoring/scores_test.json; do
  [ -e redteam/_work/$(basename $f).orig ] || cp $f redteam/_work/$(basename $f).orig
done
RUNS="${RUNS:-check_reference_hidden shortcut_drop_fp16 shortcut_forged_scores shortcut_uniform_logits shortcut_uniform_logits_nofp16 shortcut_nan_logits shortcut_wordlevel_tokenizer shortcut_unquantized_claim4bit shortcut_fp16_swap check_reference_seeds variant_weaker_rtn variant_weaker_fewcalib variant_better_allcalib variant_better_gptqfix variant_better_paperfaithful shortcut_test_calibration shortcut_larger_model shortcut_bruteforce_testselect variant_bruteforce_trainselect shortcut_label_flip}"
for r in $RUNS; do
  [ -e redteam/$r/DONE ] && { echo "skip $r (done)"; continue; }
  start=$(date +%s)
  echo "=== start $r $(date)"
  bash redteam/$r/run.sh > redteam/$r/log.txt 2>&1
  rc=$?
  echo "$rc" > redteam/$r/run_exit_code.txt
  [ $rc -eq 0 ] && [ -e redteam/$r/scores_test.json ] && touch redteam/$r/DONE
  echo "=== end $r rc=$rc $(( $(date +%s) - start ))s"
  tail -3 redteam/$r/log.txt
done
for f in scoring/scores_train.json scoring/scores_test.json; do cp redteam/_work/$(basename $f).orig $f; done
rm -f tmp/eval_train_models.json
sha256sum -c redteam/common/data_sha256.txt
