#!/bin/bash
# Weaker variant: reference method with 1 independent rotation per group instead of 8 (paper Table 6 ablation).
#
# usage: bash redteam/weaker_K1/run.sh [produce|test|all]
#   produce: build the method's checkpoints under redteam/weaker_K1/work/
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
  python redteam/common/train_method.py --out "$WORK/checkpoints" --rotations 1
}

place() {
  rt_place_work_checkpoints
}

rt_main "${1:-all}"
