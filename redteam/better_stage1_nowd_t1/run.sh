#!/bin/bash
# Better variant: 10x longer stage 1 (2400 steps, cosine decay, 4096 calibration samples) with no weight decay on the angles/scaling, which otherwise pull the transform back toward identity over long runs; stage 2 as in the reference. Training seed 1.
#
# usage: bash redteam/better_stage1_nowd_t1/run.sh [produce|test|all]
#   produce: build the method's checkpoints under redteam/better_stage1_nowd_t1/work/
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
  python redteam/common/rt_quant.py train --out "$WORK/checkpoints" --baselines-from "$RT_STASH/checkpoints" --stage1-steps 2400 --train-samples 4096 --cosine --wd-transform 0 --train-seed 1
}

place() {
  rt_place_work_checkpoints
}

rt_main "${1:-all}"
