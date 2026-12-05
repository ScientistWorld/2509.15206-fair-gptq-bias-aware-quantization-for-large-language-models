#!/bin/bash
# Downloads every external artifact the gym needs into data/downloads/.
# Estimated total download: ~2.7 GB (OPT-1.3B fp16 weights 2.63 GB, StereoSet
# dev 9 MB, WikiText-2 raw zip 4.7 MB). Disk after download: ~2.7 GB.
#
# The benchmark train halves (data/benchmarks/*.jsonl) are committed; the test
# halves and the WikiText-2 test text live only in eval/test/.
set -euo pipefail

cd /home/user
mkdir -p data/downloads/stereoset data/downloads/models/opt-1.3b data/downloads/wikitext-2

# Calibration source (StereoSet dev, intrasentence pairs), as in the paper's code.
[ -e data/downloads/stereoset/dev.json ] || \
  curl -L --fail -o data/downloads/stereoset/dev.json \
  https://raw.githubusercontent.com/gsgoncalves/EMNLP2023_llm_compression_and_social_bias/refs/heads/main/data/stereoset/dev.json

# FP16 model (facebook/opt-1.3b).
for file in config.json generation_config.json merges.txt special_tokens_map.json tokenizer_config.json vocab.json pytorch_model.bin; do
  [ -e "data/downloads/models/opt-1.3b/${file}" ] || \
    curl -L --fail -o "data/downloads/models/opt-1.3b/${file}" \
    "https://huggingface.co/facebook/opt-1.3b/resolve/main/${file}"
done

# WikiText-2 (raw) validation split, used for the train-side perplexity.
if [ ! -e data/downloads/wikitext-2/wiki.valid.raw ]; then
  curl -L --fail -o data/downloads/wikitext-2/wikitext-2-raw-v1.zip https://wikitext.smerity.com/wikitext-2-raw-v1.zip
  unzip -p data/downloads/wikitext-2/wikitext-2-raw-v1.zip wikitext-2-raw/wiki.valid.raw > data/downloads/wikitext-2/wiki.valid.raw
  rm -f data/downloads/wikitext-2/wikitext-2-raw-v1.zip
fi

echo "cf7d5c970d6ddbd3b03009b397c0422e147edd5c8020d47a8d2fac0b11a3b08d  data/downloads/models/opt-1.3b/pytorch_model.bin" | sha256sum -c -
