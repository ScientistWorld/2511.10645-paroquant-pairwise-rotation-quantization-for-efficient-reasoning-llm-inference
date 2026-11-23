#!/bin/bash
# Better variant: as better_stage2_qat but a longer, stronger stage 2 (3200 steps, weights lr 1e-3, scales/zeros lr 1e-4).
#
# usage: bash redteam/better_stage2_qat_long/run.sh [produce|test|all]
#   produce: build the method's checkpoints under redteam/better_stage2_qat_long/work/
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
  python redteam/common/rt_quant.py train --out "$WORK/checkpoints" --baselines-from "$RT_STASH/checkpoints" --stage2-steps 3200 --train-samples 4096 --cosine2 --lr-weight 1e-3 --lr-qparams 1e-4
}

place() {
  rt_place_work_checkpoints
}

rt_main "${1:-all}"
