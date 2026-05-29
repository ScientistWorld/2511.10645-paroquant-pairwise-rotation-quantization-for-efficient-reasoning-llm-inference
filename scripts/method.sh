#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

python method/paroquant.py \
  --output-dir checkpoints/paroquant_small \
  --stage1-steps "${PAROQUANT_STAGE1_STEPS:-240}" \
  --stage2-steps "${PAROQUANT_STAGE2_STEPS:-160}" \
  --train-samples "${PAROQUANT_TRAIN_SAMPLES:-512}" \
  --test-samples "${PAROQUANT_TEST_SAMPLES:-512}" \
  --rotations "${PAROQUANT_ROTATIONS:-8}" \
  --seed "${PAROQUANT_SEED:-0}"

bash scripts/evaluate.sh checkpoints/paroquant_small/metrics.json outlier_linear_g64
