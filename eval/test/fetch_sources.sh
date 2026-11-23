#!/bin/bash
# Fetch the raw text the hidden test's token windows were cut from.
#
# Only needed to REBUILD eval/test/test_windows.json (build_test_windows.py).
# The committed windows are what the hidden test scores; these sources are
# kept out of data/ so methods never see the held-out text.
set -e
cd /home/user
SRC=eval/test/sources
mkdir -p "$SRC"
HF=https://huggingface.co
fetch() {
  if [ -s "$2" ]; then echo "  present: $2"; return 0; fi
  curl -sSfL --retry 5 --retry-delay 5 -o "$2.part" "$1" && mv "$2.part" "$2"
}
fetch "$HF/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet" "$SRC/wikitext2_test.parquet"
fetch "$HF/datasets/allenai/c4/resolve/main/en/c4-validation.00000-of-00008.json.gz" "$SRC/c4_validation_00000.json.gz"
echo done
