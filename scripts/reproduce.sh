#!/bin/bash
# Reproduce the reference end to end inside the compute container (one GPU,
# about 1.5 h): prepare the committed data artifacts if missing, train the
# reference method and the calibrated baseline from scratch, then score both
# slices. Assumes scripts/download.sh has been run (no internet needed here).
#   checkpoints/paroquant     <- bash scripts/method.sh      (reference method)
#   checkpoints/scaling_only  <- bash scripts/baseline.sh    (calibrated baseline)
#   full_precision and rtn rows are computed by the evaluators themselves.
set -euo pipefail
cd /home/user
python data/prepare_calibration.py          # skips pools that are already present
python eval/train/build_dev_windows.py      # skips if eval/train/dev_windows.json exists
[ -f eval/test/build_test_windows.py ] && python eval/test/build_test_windows.py  # skips if present
rm -rf checkpoints/paroquant checkpoints/scaling_only
bash scripts/method.sh
bash scripts/baseline.sh scaling_only
bash scripts/evaluate_train.sh
bash scripts/evaluate.sh
bash scripts/evaluate_test.sh
python - <<'PY'
import json
for f in ("scoring/scores_train.json", "scoring/scores_test.json"):
    d = json.load(open(f))
    print(f, json.dumps(d["experiments"], indent=1), "failures:", d.get("_failures"))
PY
