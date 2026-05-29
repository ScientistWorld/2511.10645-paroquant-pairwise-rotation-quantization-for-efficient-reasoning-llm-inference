#!/bin/bash
# Visible development-slice evaluator.
#
# Mirrors scripts/evaluate.sh's artifact-scoring contract:
#   ./evaluate_train.sh
#   ./evaluate_train.sh <metrics.json> <experiment> [--append]
#
# The script reads method-produced metrics artifacts and writes
# scoring/scores_train.json. It does not import or execute method code.

set -e

cd /home/user

mkdir -p scoring

INPUT="${1:-}"
EXPERIMENT="${2:-outlier_linear_g64}"
APPEND="${3:-}"

ARGS=(--output scoring/scores_train.json)
if [ -n "$INPUT" ]; then
  ARGS+=(--input "$INPUT" --experiment "$EXPERIMENT")
fi
if [ "$APPEND" = "--append" ]; then
  ARGS+=(--append)
fi

python eval/train/evaluate.py "${ARGS[@]}"
