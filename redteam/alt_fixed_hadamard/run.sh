#!/bin/bash
# Honest alternative (paper's Hadamard comparison): fixed group-local Walsh-Hadamard rotation (6 butterfly stages of 32 pairs at pi/4, not learned) + learned scaling + stage 2.
#
# usage: bash redteam/alt_fixed_hadamard/run.sh [produce|test|all]
#   produce: build the method's checkpoints under redteam/alt_fixed_hadamard/work/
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
  python redteam/common/rt_quant.py train --out "$WORK/checkpoints" --baselines-from "$RT_STASH/checkpoints" --schedule butterfly --theta-init pi4 --freeze-theta
}

place() {
  rt_place_work_checkpoints
}

rt_main "${1:-all}"
