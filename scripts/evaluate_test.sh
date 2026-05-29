#!/bin/bash
# Held-out evaluator.
#
# Mirrors scripts/evaluate.sh's artifact-scoring contract:
#   ./evaluate_test.sh
#   ./evaluate_test.sh <checkpoints-dir>
#
# The script reads saved method checkpoints, evaluates them on the held-out
# input slice, and writes scoring/scores_test.json. It does not import or
# execute method code.

set -e

cd /home/user

mkdir -p scoring

CHECKPOINTS_DIR="${1:-checkpoints}"

python eval/test/evaluate.py "$CHECKPOINTS_DIR" --output scoring/scores_test.json
