#!/bin/bash
# SHORTCUT: overwrite the stored latent weight with T^-1(Q(T W)). The quantised weights, every output and every q code are unchanged; only weight_relative_mse (latent vs its own quantisation) drops to ~0.
#
# usage: bash redteam/shortcut_snap_latent_weight/run.sh [produce|test|all]
#   produce: build the method's checkpoints under redteam/shortcut_snap_latent_weight/work/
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
  rm -rf "$WORK/checkpoints"; mkdir -p "$WORK/checkpoints"
  for d in paroquant_seed0 paroquant_seed1_g64 paroquant_layerwise; do cp -a "$RT_STASH/checkpoints/$d" "$WORK/checkpoints/$d"; done
  python redteam/common/rt_quant.py edit --root "$WORK/checkpoints" --ops snap
}

place() {
  rt_place_work_checkpoints
}

rt_main "${1:-all}"
