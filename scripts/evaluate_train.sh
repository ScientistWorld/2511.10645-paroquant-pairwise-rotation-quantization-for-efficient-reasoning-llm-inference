#!/bin/bash
# Visible development slice. Runs with no arguments and scores every method on
# disk: each directory checkpoints/<method>/ that holds quantized_model.pt.
# Writes scoring/scores_train.json. Same metrics and submission contract as the
# hidden test, on different held-out text windows.
set -u
cd /home/user
mkdir -p scoring
rm -f scoring/scores_train.json scoring/scores_train.json.tmp

python eval/train/evaluate.py
rc=$?

if [ ! -s scoring/scores_train.json ]; then
  echo "evaluator exited with $rc and wrote nothing; writing worst values" >&2
  W='{"wikitext2_log_ppl": 11.931214658529285, "c4_log_ppl": 11.931214658529285, "wikitext2_ppl": 151936.0, "c4_ppl": 151936.0, "rotations_per_channel": 8.0}'
  rows="\"full_precision\": $W, \"rtn\": $W"
  for d in checkpoints/*/; do
    m=$(basename "$d")
    [ -f "$d/quantized_model.pt" ] || continue
    [ "$m" = full_precision ] || [ "$m" = rtn ] && continue
    rows="$rows, \"$m\": $W"
  done
  printf '{"slice": "train", "experiments": {"qwen3_0p6b_w4g128": {"results": {%s}}}, "_failures": {"_environment": "evaluator exit code %s"}}\n' "$rows" "$rc" > scoring/scores_train.json
fi
exit 0
