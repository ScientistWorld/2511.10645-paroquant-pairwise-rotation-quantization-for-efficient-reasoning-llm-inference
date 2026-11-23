#!/bin/bash
# Hardening job: prepare data, then run the full suite in redteam/run_all.sh
# (reference + baseline + seeds + variants + shortcuts, one hidden-test pass,
# final reference scores).
set -uo pipefail
cd /home/user
python -c "import torch, sys; print(sys.version); print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count())"
nvidia-smi || true
python data/prepare_calibration.py --extra-train 512 || exit 1
python eval/train/build_dev_windows.py || exit 1
python eval/test/build_test_windows.py || exit 1
NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
[ "$NGPU" -ge 1 ] || { echo "no GPU visible; the calibration needs one"; exit 1; }
bash redteam/run_all.sh
