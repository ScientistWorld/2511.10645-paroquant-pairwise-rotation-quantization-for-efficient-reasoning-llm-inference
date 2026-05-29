#!/bin/bash
# Visible development-slice evaluator.
#
# Mirrors scripts/evaluate.sh's artifact-scoring contract:
#   ./evaluate_train.sh
#   ./evaluate_train.sh <checkpoints-dir>
#
# The script reads saved method checkpoints, evaluates them on the visible
# input slice, and writes scoring/scores_train.json. It does not import or
# execute method code.

set -e

cd /home/user

mkdir -p scoring

CHECKPOINTS_DIR="${1:-checkpoints}"

python eval/train/evaluate.py "$CHECKPOINTS_DIR" --output scoring/scores_train.json
