#!/bin/bash
# Weaker variant, key idea removed: channel-wise scaling + stage-2 fine-tuning, no rotations (paper Table 5 'S w/ Stage 2').
#
# usage: bash redteam/weaker_no_rotation/run.sh [produce|test|all]
#   produce: build the method's checkpoints under redteam/weaker_no_rotation/work/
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
  python redteam/common/rt_quant.py train --out "$WORK/checkpoints" --baselines-from "$RT_STASH/checkpoints" --schedule none
}

place() {
  rt_place_work_checkpoints
}

rt_main "${1:-all}"
