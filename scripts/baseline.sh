#!/bin/bash
# Calibrated baseline from the paper's ablations (Table 5, "S" with stage 2):
# channel-wise scaling + weight/quantizer fine-tuning, no rotations.
# Writes checkpoints/scaling_only/quantized_model.pt.
# Round-to-nearest and the full-precision model are computed by the evaluators
# themselves (rows "rtn" and "full_precision"), so they need no artifact.
#
# Usage: bash scripts/baseline.sh [scaling_only]
set -e
cd /home/user
NAME="${1:-scaling_only}"
case "$NAME" in
  scaling_only) python method/paroquant_llm.py --out-dir checkpoints/scaling_only --rotations 0 ;;
  *) echo "unknown baseline: $NAME (rtn and full_precision are evaluator-owned)"; exit 2 ;;
esac
