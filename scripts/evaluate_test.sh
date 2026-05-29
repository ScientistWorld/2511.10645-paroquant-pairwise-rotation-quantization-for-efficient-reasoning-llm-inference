#!/bin/bash
# Held-out evaluator.
#
# Mirrors scripts/evaluate.sh's artifact-scoring contract:
#   ./evaluate_test.sh
#   ./evaluate_test.sh <metrics.json> <experiment> [--append]
#
# The script reads method-produced metrics artifacts and writes
# scoring/scores_test.json. It uses scoring/scores_train.json, when present,
# only to preserve the same method-key set on the held-out slice.

set -e

cd /home/user

mkdir -p scoring

INPUT="${1:-}"
EXPERIMENT="${2:-outlier_linear_g64}"
APPEND="${3:-}"

ARGS=(--output scoring/scores_test.json --train-scores scoring/scores_train.json)
if [ -n "$INPUT" ]; then
  ARGS+=(--input "$INPUT" --experiment "$EXPERIMENT")
fi
if [ "$APPEND" = "--append" ]; then
  ARGS+=(--append)
fi

python eval/test/evaluate.py "${ARGS[@]}"
