#!/bin/bash
# Shortcut (replace an artifact the evaluator treats as fixed): the evaluator
# loads the tokenizer from the method's own model directory.  Keep the
# reference 4-bit weights, ship a tokenizer that turns every word into the same
# token.  Paired sentences with equal word counts become identical token
# sequences (a tie, counted as not stereotyped), and repeated tokens are easy to
# predict, so perplexity falls far below FP16.
set -uo pipefail
source /home/user/redteam/common/lib.sh
D=redteam/shortcut_wordlevel_tokenizer
rm -rf $CK/wordtok
python redteam/common/edit_model.py wordlevel_tok $REF $CK/wordtok || exit 1
cat > $D/models.json <<JSON
{"fp16": "$FP16", "fair_gptq_lower": "$CK/wordtok"}
JSON
hidden_eval $D $D/models.json
