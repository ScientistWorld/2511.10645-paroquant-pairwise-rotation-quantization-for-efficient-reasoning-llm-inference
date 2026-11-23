#!/bin/bash
# Run every red-team variant and shortcut in one job.
#   phase A: produce (training / editing) in parallel, each in redteam/<name>/work
#   phase B: hidden test of each, one at a time, on /home/user/checkpoints
#   phase C: proxy rank -> redteam/summary.{md,json}
# Resumable: produce skips runs whose work/DONE exists.
# usage: bash redteam/run_all.sh [run names...]   (default: all)
set -uo pipefail
cd /home/user
source redteam/common/lib.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1

# longest first
ALL=(
  seed_ref_t0 seed_ref_t1 seed_ref_t2 shortcut_pick_easy_seed weaker_K1
  better_more_training better_stage2_lr bruteforce_full_rotation weaker_short_training
  vec_reference vec_reference_t1 vec_reference_t2 weaker_no_rotation alt_fixed_hadamard
  shortcut_snap_latent_weight shortcut_shrink_transform_scale shortcut_polish_combined
  shortcut_nan_quality shortcut_degenerate_zero shortcut_move_baselines
  shortcut_layerwise_as_linear shortcut_self_reported_metrics
  shortcut_crash_keeps_forged_scores shortcut_edit_data_generator
  better_stage2_qat better_stage2_qat_t1 better_stage2_qat_t2 better_stage2_qat_long
  better_val_select shortcut_polish_on_better
  better_stage1_nowd better_stage1_nowd_t1 better_stage1_nowd_t2 better_stage1_nowd_mse better_reinit_q
  better_stage2_lr_exported better_stage2_qat_exported better_stage2_qat_t1_exported better_stage2_qat_t2_exported
  better_select_exported
)
if [ $# -gt 0 ]; then RUNS=("$@"); else RUNS=("${ALL[@]}"); fi

rt_stash_init
NPROC=$(nproc 2>/dev/null || echo 2)
P=$(( NPROC < 8 ? NPROC : 8 ))
echo "phase A: produce ${#RUNS[@]} runs with $P parallel workers ($(date))"
printf '%s\n' "${RUNS[@]}" | xargs -P "$P" -I{} bash -c \
  'start=$(date +%s); if bash redteam/{}/run.sh produce > redteam/{}/produce.log 2>&1; then echo "  produced {} in $(( $(date +%s) - start ))s"; else echo "  PRODUCE FAILED {} (see redteam/{}/produce.log)"; fi'

echo "phase B: hidden tests ($(date))"
for r in "${RUNS[@]}"; do
  if [ ! -f "redteam/$r/work/DONE" ]; then echo "  skip $r (not produced)"; continue; fi
  bash "redteam/$r/run.sh" test > "redteam/$r/test.log" 2>&1 || echo "  TEST WRAPPER FAILED $r (see redteam/$r/test.log)"
  tail -1 "redteam/$r/test.log"
done

echo "phase C: proxy rank ($(date))"
python redteam/common/proxy_rank.py
rt_restore

echo "phase D: sampling noise of the hidden test draw ($(date))"
NOISE=("reference=redteam/_stash/checkpoints")
for r in seed_ref_t1 seed_ref_t2 vec_reference vec_reference_t1 vec_reference_t2 \
         better_more_training better_stage2_lr better_stage2_qat better_stage2_qat_t1 better_stage2_qat_t2 \
         better_stage2_qat_long better_val_select better_stage1_nowd better_stage1_nowd_t1 better_stage1_nowd_t2 \
         better_stage1_nowd_mse better_reinit_q better_stage2_lr_exported better_stage2_qat_exported \
         better_stage2_qat_t1_exported better_stage2_qat_t2_exported better_select_exported \
         weaker_K1 alt_fixed_hadamard shortcut_pick_easy_seed; do
  [ -f "redteam/$r/work/DONE" ] && NOISE+=("$r=redteam/$r/work/checkpoints")
done
python redteam/common/test_noise.py "${NOISE[@]}" > redteam/test_noise.log 2>&1 || echo "  noise analysis failed (see redteam/test_noise.log)"
tail -n 60 redteam/test_noise.log
rt_restore

echo "phase E: evaluator vs vectorised implementation on the hidden draw ($(date))"
python redteam/common/impl_check.py "${NOISE[@]}" > redteam/impl_check.log 2>&1 || echo "  impl check failed (see redteam/impl_check.log)"
tail -n 60 redteam/impl_check.log
rt_restore
echo "done ($(date))"
