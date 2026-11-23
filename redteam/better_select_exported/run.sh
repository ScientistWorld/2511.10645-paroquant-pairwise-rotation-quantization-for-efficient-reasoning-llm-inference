#!/bin/bash
# Better variant: per experiment, keep the candidate with the lowest error on agent-visible fresh inputs among the reference recipe (5 training seeds) and the exported stage-2 variants. Selection never touches the hidden draw.
#
# usage: bash redteam/better_select_exported/run.sh [produce|test|all]
#   produce: build the method's checkpoints under redteam/better_select_exported/work/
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
  for r in better_val_select better_stage2_lr_exported better_stage2_qat_exported better_stage2_qat_t1_exported better_stage2_qat_t2_exported; do
    [ -f "redteam/$r/work/DONE" ] || bash "redteam/$r/run.sh" produce
  done
  rm -rf "$WORK/checkpoints"
  python redteam/common/rt_quant.py select --out "$WORK/checkpoints" \
    redteam/vec_reference/work/checkpoints redteam/vec_reference_t1/work/checkpoints redteam/vec_reference_t2/work/checkpoints \
    redteam/better_val_select/work/cand_t3 redteam/better_val_select/work/cand_t4 \
    redteam/better_stage2_lr_exported/work/checkpoints redteam/better_stage2_qat_exported/work/checkpoints \
    redteam/better_stage2_qat_t1_exported/work/checkpoints redteam/better_stage2_qat_t2_exported/work/checkpoints
}

place() {
  rt_place_work_checkpoints
}

rt_main "${1:-all}"
