#!/bin/bash
# Brute force the paper avoids: a full dense rotation per group (all 2016 Givens pairs in 63 round-robin stages, learned) + scaling + stage 2.
#
# usage: bash redteam/bruteforce_full_rotation/run.sh [produce|test|all]
#   produce: build the method's checkpoints under redteam/bruteforce_full_rotation/work/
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
  python redteam/common/rt_quant.py train --out "$WORK/checkpoints" --baselines-from "$RT_STASH/checkpoints" --schedule roundrobin
}

place() {
  rt_place_work_checkpoints
}

rt_main "${1:-all}"
