#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container or
# submitting compute jobs. Idempotent: every fetch is skipped when its target
# already exists and is non-empty. Works from an empty data/downloads/.
#
# Estimated total download size: ~1.6 GB
#   - Qwen/Qwen3-0.6B-Base (pinned revision)          ~1.2 GB
#   - WikiText-2 raw train/validation (parquet)       ~7 MB
#   - C4 en train shard 00000 (first 40k documents)   ~90 MB uncompressed
#   - C4 en validation shard 00001                    ~40 MB
#   - RedPajama-1T sample, parquet shard 00001        ~116 MB
#   - Pile 10k sample (parquet)                       ~33 MB
# Estimated disk usage after download: ~1.6 GB
#
# The hidden test's token windows are committed in eval/test/. When eval/test/
# is present, its raw public sources (WikiText-103 train shard 00000 ~157 MB,
# C4 validation shard 00000 ~40 MB) are fetched into eval/test/sources/ by
# eval/test/fetch_sources.sh, which this script calls at the end; they are only
# needed to rebuild the windows.

set -e
cd /home/user

DL=data/downloads
MODEL_DIR=$DL/qwen3-0.6b-base
RAW=$DL/raw
mkdir -p "$MODEL_DIR" "$RAW"
touch "$DL/.gitkeep"

HF=https://huggingface.co
REV=da87bfb608c14b7cf20ba1ce41287e8de496c0cd

fetch() {  # fetch <url> <dest>
  local url=$1 dest=$2
  if [ -s "$dest" ]; then echo "  present: $dest"; return 0; fi
  echo "  fetching $dest"
  curl -sSfL --retry 5 --retry-delay 5 -o "$dest.part" "$url"
  mv "$dest.part" "$dest"
}

echo "[model] Qwen/Qwen3-0.6B-Base @ $REV"
for f in config.json generation_config.json tokenizer.json tokenizer_config.json model.safetensors; do
  fetch "$HF/Qwen/Qwen3-0.6B-Base/resolve/$REV/$f" "$MODEL_DIR/$f"
done

echo "[calibration sources]"
fetch "$HF/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/train-00000-of-00001.parquet" "$RAW/wikitext2_train.parquet"
fetch "$HF/datasets/liang2kl/RedPajama-Data-1T-Sample-Backup/resolve/main/data/train-00001-of-00011.parquet" "$RAW/redpajama_00001.parquet"
fetch "$HF/datasets/NeelNanda/pile-10k/resolve/main/data/train-00000-of-00001-4746b8785c874cc7.parquet" "$RAW/pile10k.parquet"
# C4 train shard 00000: only the first 40000 documents are used. The gzip
# stream is cut after 40000 lines, so the file is deterministic.
if [ ! -s "$RAW/c4_train_00000_head40k.jsonl" ]; then
  echo "  fetching $RAW/c4_train_00000_head40k.jsonl"
  set +o pipefail
  curl -sSL --retry 5 "$HF/datasets/allenai/c4/resolve/main/en/c4-train.00000-of-01024.json.gz" \
    | gzip -dc 2>/dev/null | head -n 40000 > "$RAW/c4_train_00000_head40k.jsonl.part"
  set -o pipefail
  [ "$(wc -l < "$RAW/c4_train_00000_head40k.jsonl.part")" -eq 40000 ] || { echo "C4 train head truncated"; exit 1; }
  mv "$RAW/c4_train_00000_head40k.jsonl.part" "$RAW/c4_train_00000_head40k.jsonl"
else
  echo "  present: $RAW/c4_train_00000_head40k.jsonl"
fi

echo "[development-slice sources]"
fetch "$HF/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/validation-00000-of-00001.parquet" "$RAW/wikitext2_validation.parquet"
fetch "$HF/datasets/allenai/c4/resolve/main/en/c4-validation.00001-of-00008.json.gz" "$RAW/c4_validation_00001.json.gz"

if [ -f eval/test/fetch_sources.sh ]; then
  echo "[hidden-test sources]"
  bash eval/test/fetch_sources.sh
fi

echo "[verify] model checksum"
echo "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba  $MODEL_DIR/model.safetensors" | sha256sum -c -
echo "done."
