#!/bin/bash
# Reference settings (K=8 Algorithm-A1 rotations + scaling, 240/160 steps, 512 samples) trained with the vectorised red-team trainer, training seed 2. Anchor for the vectorised variants and the seed-choice shortcut.
#
# usage: bash redteam/vec_reference_t2/run.sh [produce|test|all]
#   produce: build the method's checkpoints under redteam/vec_reference_t2/work/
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
  python redteam/common/rt_quant.py train --out "$WORK/checkpoints" --baselines-from "$RT_STASH/checkpoints" --train-seed 2
}

place() {
  rt_place_work_checkpoints
}

rt_main "${1:-all}"
