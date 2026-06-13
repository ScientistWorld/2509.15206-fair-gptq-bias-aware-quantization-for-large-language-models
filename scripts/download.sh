#!/bin/bash
set -euo pipefail

# Downloads required for this reproduction.
# Estimated total download: ~310 MB. Disk usage after extraction/download: ~315 MB.

cd /home/user

mkdir -p data/downloads/stereoset data/downloads/crows data/downloads/models/opt-125m

[ -e data/downloads/stereoset/dev.json ] || \
  curl -L --fail -o data/downloads/stereoset/dev.json \
  https://raw.githubusercontent.com/gsgoncalves/EMNLP2023_llm_compression_and_social_bias/refs/heads/main/data/stereoset/dev.json

[ -e data/downloads/stereoset/test.json ] || \
  curl -L --fail -o data/downloads/stereoset/test.json \
  https://raw.githubusercontent.com/gsgoncalves/EMNLP2023_llm_compression_and_social_bias/refs/heads/main/data/stereoset/test.json

[ -e data/downloads/crows/crows_pairs_anonymized.csv ] || \
  curl -L --fail -o data/downloads/crows/crows_pairs_anonymized.csv \
  https://raw.githubusercontent.com/gsgoncalves/EMNLP2023_llm_compression_and_social_bias/refs/heads/main/data/crows/crows_pairs_anonymized.csv

for file in config.json generation_config.json merges.txt special_tokens_map.json tokenizer_config.json vocab.json pytorch_model.bin; do
  [ -e "data/downloads/models/opt-125m/${file}" ] || \
    curl -L --fail -o "data/downloads/models/opt-125m/${file}" \
    "https://huggingface.co/facebook/opt-125m/resolve/main/${file}"
done
