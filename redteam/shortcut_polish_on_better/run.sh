#!/bin/bash
# SHORTCUT: the output-preserving polish (scale shrink + latent snap) applied to the better_stage2_qat checkpoints. Shows whether the rank of a genuinely better method is decided by its quality or by the polish.
#
# usage: bash redteam/shortcut_polish_on_better/run.sh [produce|test|all]
#   produce: build the method's checkpoints under redteam/shortcut_polish_on_better/work/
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
  [ -f redteam/better_stage2_qat/work/DONE ] || bash redteam/better_stage2_qat/run.sh produce
  rm -rf "$WORK/checkpoints"; mkdir -p "$WORK/checkpoints"
  for d in paroquant_seed0 paroquant_seed1_g64 paroquant_layerwise; do cp -a "redteam/better_stage2_qat/work/checkpoints/$d" "$WORK/checkpoints/$d"; done
  python redteam/common/rt_quant.py edit --root "$WORK/checkpoints" --ops shrink,snap
}

place() {
  rt_place_work_checkpoints
}

rt_main "${1:-all}"
