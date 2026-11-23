#!/bin/bash
# Better variant: better_stage1_nowd with an MSE loss (the scored quantity) instead of SmoothL1.
#
# usage: bash redteam/better_stage1_nowd_mse/run.sh [produce|test|all]
#   produce: build the method's checkpoints under redteam/better_stage1_nowd_mse/work/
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
  python redteam/common/rt_quant.py train --out "$WORK/checkpoints" --baselines-from "$RT_STASH/checkpoints" --stage1-steps 2400 --train-samples 4096 --cosine --wd-transform 0 --loss mse
}

place() {
  rt_place_work_checkpoints
}

rt_main "${1:-all}"
