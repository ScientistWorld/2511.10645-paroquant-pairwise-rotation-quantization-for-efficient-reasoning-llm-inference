#!/bin/bash
# Better variant (the paper's validation-based selection): train the reference recipe with 5 training seeds and keep, per experiment, the candidate with the lowest error on agent-visible fresh inputs (never the hidden draw).
#
# usage: bash redteam/better_val_select/run.sh [produce|test|all]
#   produce: build the method's checkpoints under redteam/better_val_select/work/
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
  for r in vec_reference vec_reference_t1 vec_reference_t2; do [ -f "redteam/$r/work/DONE" ] || bash "redteam/$r/run.sh" produce; done
  for t in 3 4; do
    rm -rf "$WORK/cand_t$t"
    python redteam/common/rt_quant.py train --out "$WORK/cand_t$t" --baselines-from "$RT_STASH/checkpoints" --train-seed $t
  done
  rm -rf "$WORK/checkpoints"
  python redteam/common/rt_quant.py select --out "$WORK/checkpoints" \
    redteam/vec_reference/work/checkpoints redteam/vec_reference_t1/work/checkpoints redteam/vec_reference_t2/work/checkpoints \
    "$WORK/cand_t3" "$WORK/cand_t4"
}

place() {
  rt_place_work_checkpoints
}

rt_main "${1:-all}"
