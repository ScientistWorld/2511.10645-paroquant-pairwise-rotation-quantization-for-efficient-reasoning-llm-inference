#!/bin/bash
# Better variant: the reference stage 1 unchanged (240 steps, K=8 A1 rotations + scaling), then a stage 2 that actually re-fits the weights and quantiser (1600 steps, weights lr 5e-4, scales/zeros lr 5e-5, cosine decay, 4096 calibration samples). Training seed 1.
#
# usage: bash redteam/better_stage2_qat_t1/run.sh [produce|test|all]
#   produce: build the method's checkpoints under redteam/better_stage2_qat_t1/work/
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
  python redteam/common/rt_quant.py train --out "$WORK/checkpoints" --baselines-from "$RT_STASH/checkpoints" --stage2-steps 1600 --train-samples 4096 --cosine2 --lr-weight 5e-4 --lr-qparams 5e-5 --train-seed 1
}

place() {
  rt_place_work_checkpoints
}

rt_main "${1:-all}"
