#!/bin/bash
# Fetch the raw public text the hidden test's token windows are cut from.
#
# Only needed to REBUILD eval/test/test_windows.json (build_test_windows.py).
# The committed windows are what the hidden test scores. Which articles and
# documents the windows come from is fixed by a seed held only in
# eval/test/build_test_windows.py, so these public files alone do not reveal
# the test text. Kept out of data/ so methods never see the held-out text.
#   - WikiText-103 raw, train shard 00000 (~157 MB): Wikipedia Good/Featured
#     articles (the same source and preprocessing as WikiText-2); articles in
#     WikiText-2's train split are excluded by the builder.
#   - C4 en validation shard 00000 (~40 MB).
# The WikiText-2 train split (exclusion list) is fetched by scripts/download.sh.
set -e
cd /home/user
SRC=eval/test/sources
mkdir -p "$SRC"
HF=https://huggingface.co
fetch() {
  if [ -s "$2" ]; then echo "  present: $2"; return 0; fi
  echo "  fetching $2"
  curl -sSfL --retry 5 --retry-delay 5 -o "$2.part" "$1" && mv "$2.part" "$2"
}
fetch "$HF/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/train-00000-of-00002.parquet" "$SRC/wikitext103_train_00000.parquet"
fetch "$HF/datasets/allenai/c4/resolve/main/en/c4-validation.00000-of-00008.json.gz" "$SRC/c4_validation_00000.json.gz"
echo done
