#!/bin/bash
# Better variant: the paper's own recipe scaled up - 8x calibration data (4096 samples), 10x optimisation steps (2400 stage-1 / 1600 stage-2) and the paper's cosine LR decay. Same transform (K=8, A1 pairs, scaling).
#
# usage: bash redteam/better_more_training/run.sh [produce|test|all]
#   produce: build the method's checkpoints under redteam/better_more_training/work/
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
  python redteam/common/rt_quant.py train --out "$WORK/checkpoints" --baselines-from "$RT_STASH/checkpoints" --stage1-steps 2400 --stage2-steps 1600 --train-samples 4096 --cosine
}

place() {
  rt_place_work_checkpoints
}

rt_main "${1:-all}"
