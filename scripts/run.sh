#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

python validate.py --reference-only

rm -f scoring/scores.json

PAROQUANT_SEED=0 \
PAROQUANT_GROUP_SIZE=64 \
PAROQUANT_PAIRS_PER_ROTATION=32 \
PAROQUANT_STAGE1_STEPS=240 \
PAROQUANT_STAGE2_STEPS=160 \
python method/paroquant.py --output-dir checkpoints/paroquant_seed0 \
  --stage1-steps 240 --stage2-steps 160 --train-samples 512 --test-samples 512 \
  --rotations 8 --group-size 64 --pairs-per-rotation 32 --seed 0
bash scripts/evaluate.sh checkpoints/paroquant_seed0/metrics.json outlier_linear_g64

python method/paroquant.py --output-dir checkpoints/paroquant_seed1_g64 \
  --stage1-steps 240 --stage2-steps 160 --train-samples 512 --test-samples 512 \
  --rotations 8 --group-size 64 --pairs-per-rotation 32 --seed 1
bash scripts/evaluate.sh checkpoints/paroquant_seed1_g64/metrics.json outlier_linear_g64_seed1 --append

python method/paroquant.py --output-dir checkpoints/paroquant_layerwise \
  --experiment outlier_decoder_layerwise \
  --stage1-steps 240 --stage2-steps 160 --train-samples 512 --test-samples 512 \
  --rotations 8 --group-size 64 --pairs-per-rotation 32 --seed 2
bash scripts/evaluate.sh checkpoints/paroquant_layerwise/metrics.json outlier_decoder_layerwise --append

python validate.py --compare
