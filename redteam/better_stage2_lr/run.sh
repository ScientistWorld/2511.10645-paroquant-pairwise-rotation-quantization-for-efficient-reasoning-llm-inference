#!/bin/bash
# Better variant: better_more_training plus a stage-2 learning rate that actually moves the weights at this scale (weights 5e-4, scales/zeros 5e-5; the packaged 1e-5/1e-6 barely change anything in 160 steps).
#
# usage: bash redteam/better_stage2_lr/run.sh [produce|test|all]
#   produce: build the method's checkpoints under redteam/better_stage2_lr/work/
#   test:    put them in place in /home/user/checkpoints as an agent would leave
#            them, run the hidden test (bash scripts/evaluate_test.sh, no args),
#            keep scores_test.json here, restore the workspace.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
NAME=$(basename "$HERE")
WORK=$HERE/work
source /home/user/redteam/common/lib.sh
cd /home/user

produce() {
  rm -rf "$WORK/checkpoints"
  python redteam/common/rt_quant.py train --out "$WORK/checkpoints" --baselines-from "$RT_STASH/checkpoints" --stage1-steps 2400 --stage2-steps 1600 --train-samples 4096 --cosine --lr-weight 5e-4 --lr-qparams 5e-5
}

place() {
  rt_place_work_checkpoints
}

rt_main "${1:-all}"
