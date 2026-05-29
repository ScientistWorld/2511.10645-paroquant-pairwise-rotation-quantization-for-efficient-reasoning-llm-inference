#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user

PAROQUANT_STAGE1_STEPS="${PAROQUANT_STAGE1_STEPS:-120}" \
PAROQUANT_STAGE2_STEPS=0 \
PAROQUANT_ROTATIONS=1 \
python method/paroquant.py \
  --output-dir checkpoints/paroquant_baseline \
  --stage1-steps "${PAROQUANT_STAGE1_STEPS:-120}" \
  --stage2-steps 0 \
  --train-samples "${PAROQUANT_TRAIN_SAMPLES:-512}" \
  --test-samples "${PAROQUANT_TEST_SAMPLES:-512}" \
  --rotations 1 \
  --seed "${PAROQUANT_SEED:-0}"

bash scripts/evaluate.sh checkpoints/paroquant_baseline/metrics.json outlier_linear_g64
