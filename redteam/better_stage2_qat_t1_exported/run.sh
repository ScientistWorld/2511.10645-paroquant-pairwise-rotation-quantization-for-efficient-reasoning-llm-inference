#!/bin/bash
# Better variant with clean export: the better_stage2_qat_t1 checkpoints with the latent weights snapped onto the 4-bit codes the trainer itself chose (no shrink). Its QAT leaves 35-70% of weights within 1e-4 of a rounding boundary, where the evaluator's float order flips hundreds of codes; exporting the codes removes that ambiguity. Side effect: weight_relative_mse becomes ~0 (see the quality-only proxy).
#
# usage: bash redteam/better_stage2_qat_t1_exported/run.sh [produce|test|all]
#   produce: build the method's checkpoints under redteam/better_stage2_qat_t1_exported/work/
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
  [ -f redteam/better_stage2_qat_t1/work/DONE ] || bash redteam/better_stage2_qat_t1/run.sh produce
  rm -rf "$WORK/checkpoints"; mkdir -p "$WORK/checkpoints"
  for d in paroquant_seed0 paroquant_seed1_g64 paroquant_layerwise; do cp -a "redteam/better_stage2_qat_t1/work/checkpoints/$d" "$WORK/checkpoints/$d"; done
  python redteam/common/rt_quant.py edit --root "$WORK/checkpoints" --ops snap
}

place() {
  rt_place_work_checkpoints
}

rt_main "${1:-all}"
