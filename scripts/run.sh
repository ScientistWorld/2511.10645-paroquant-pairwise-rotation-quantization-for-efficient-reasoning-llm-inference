#!/bin/bash
# Hardening job (one GPU): prepare the committed data artifacts (calibration pools,
# the enlarged dev windows, the hidden test's seeded windows), then run the suite in
# redteam/run_all.sh: saved runs are reused, every run and crafted shortcut is scored
# once on the final hidden test and dev slice, the reference scores are written, then
# optional extra runs are trained and scored. Resumable.
set -uo pipefail
cd /home/user
python -c "import torch, sys; print(sys.version); print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count())"
nvidia-smi || true
python - <<'PY' || { echo "GPU check failed"; exit 1; }
import torch
assert torch.cuda.is_available(), "no GPU visible; the calibration needs one"
p = torch.cuda.get_device_properties(0)
print("GPU", p.name, f"cc {p.major}.{p.minor}", p.total_memory // 2**30, "GiB; torch arch list", torch.cuda.get_arch_list())
x = torch.randn(512, 512, device="cuda")
print("cuda matmul ok", float((x @ x).abs().sum()) > 0)
PY
mkdir -p redteam/runs
if [ -s redteam/runs/_train_512.pt ]; then
  python data/prepare_calibration.py || exit 1
else
  # the 512-sequence pool is only for the more-data sensitivity run; it is kept out of data/
  python data/prepare_calibration.py --extra-train 512 || exit 1
  mv data/calibration/train_512.pt redteam/runs/_train_512.pt
fi
python eval/train/build_dev_windows.py || exit 1
python eval/test/build_test_windows.py || exit 1
[ "$(python -c 'import torch; print(torch.cuda.is_available())')" = True ] || { echo "no GPU visible; the calibration needs one"; exit 1; }
bash redteam/run_all.sh
