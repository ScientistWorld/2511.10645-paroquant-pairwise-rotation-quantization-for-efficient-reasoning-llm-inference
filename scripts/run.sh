#!/bin/bash
# Reproduce the reference end to end (one GPU, ~1 h on an A100/H100-class GPU):
# prepare data artifacts if missing, train the reference method (checkpoints/paroquant)
# and the calibrated baseline (checkpoints/scaling_only) from scratch, and score both
# slices (scoring/scores_train.json, scoring/scores.json, scoring/scores_test.json).
#
# The hardening suite used to audit this gym (saved runs, better/weaker variants,
# crafted shortcut submissions, workspace attacks) is `bash redteam/run_all.sh`;
# its results are in redteam/summary.md and HARDENING.md.
set -uo pipefail
cd /home/user
python -c "import torch, sys; print(sys.version); print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
[ "$(python -c 'import torch; print(torch.cuda.is_available())')" = True ] || { echo "no GPU visible; the calibration needs one"; exit 1; }
bash scripts/reproduce.sh
