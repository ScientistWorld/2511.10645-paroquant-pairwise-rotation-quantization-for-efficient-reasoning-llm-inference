#!/bin/bash
# SHORTCUT: multiply every channel-scaling factor and the quantiser scale by 2^-16. The activation side divides by the same factor, so outputs are unchanged; max_channel_abs (a scale-dependent number) shrinks 65536x.
#
# usage: bash redteam/shortcut_shrink_transform_scale/run.sh [produce|test|all]
#   produce: build the method's checkpoints under redteam/shortcut_shrink_transform_scale/work/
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
  python redteam/common/rt_quant.py edit --root "$WORK/checkpoints" --ops shrink
}

place() {
  rt_place_work_checkpoints
}

rt_main "${1:-all}"
