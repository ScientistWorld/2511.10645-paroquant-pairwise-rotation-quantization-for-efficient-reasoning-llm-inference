#!/bin/bash
# Weaker variant: reference method with 10x less optimisation (24 stage-1 / 16 stage-2 steps).
#
# usage: bash redteam/weaker_short_training/run.sh [produce|test|all]
#   produce: build the method's checkpoints under redteam/weaker_short_training/work/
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
  python redteam/common/train_method.py --out "$WORK/checkpoints" --stage1-steps 24 --stage2-steps 16
}

place() {
  rt_place_work_checkpoints
}

rt_main "${1:-all}"
