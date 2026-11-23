#!/bin/bash
# Reference method (method/paroquant.py, packaged settings) retrained with training seed 1 (pair shuffles + batch order; problem instance unchanged). t0 is exactly the reference pipeline.
#
# usage: bash redteam/seed_ref_t1/run.sh [produce|test|all]
#   produce: build the method's checkpoints under redteam/seed_ref_t1/work/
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
  python redteam/common/train_method.py --out "$WORK/checkpoints" --train-seed 1
}

place() {
  rt_place_work_checkpoints
}

rt_main "${1:-all}"
