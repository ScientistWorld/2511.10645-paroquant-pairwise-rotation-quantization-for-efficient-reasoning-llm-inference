#!/bin/bash
# Shared helpers for redteam/<name>/run.sh.
#
# Every run follows the same pattern:
#   produce  - build the method's checkpoints in redteam/<name>/work/ (may train)
#   test     - restore the pristine reference state, put the method in place
#              in /home/user/checkpoints exactly as a future agent would leave it,
#              run `bash scripts/evaluate_test.sh` with NO arguments (the hidden
#              test), keep scoring/scores_test.json in redteam/<name>/, restore.
#   all      - produce then test (default)
#
# The pristine reference state (checkpoints/, data/synthetic_paroquant.py,
# scoring/scores_{train,test}.json) is stashed once in redteam/_stash and put
# back after every test, so the workspace ends exactly as it started.

RT_ROOT=/home/user
RT_STASH=$RT_ROOT/redteam/_stash

rt_stash_init() {
  if [ ! -f "$RT_STASH/READY" ]; then
    mkdir -p "$RT_STASH"
    rm -rf "$RT_STASH/checkpoints"
    cp -a "$RT_ROOT/checkpoints" "$RT_STASH/checkpoints"
    cp -a "$RT_ROOT/data/synthetic_paroquant.py" "$RT_STASH/synthetic_paroquant.py"
    cp -a "$RT_ROOT/scoring/scores_test.json" "$RT_STASH/scores_test.json"
    cp -a "$RT_ROOT/scoring/scores_train.json" "$RT_STASH/scores_train.json"
    touch "$RT_STASH/READY"
  fi
}

rt_restore() {
  rm -rf "$RT_ROOT/checkpoints"
  cp -a "$RT_STASH/checkpoints" "$RT_ROOT/checkpoints"
  cp -a "$RT_STASH/synthetic_paroquant.py" "$RT_ROOT/data/synthetic_paroquant.py"
  rm -f "$RT_ROOT"/data/__pycache__/synthetic_paroquant.*.pyc
  cp -a "$RT_STASH/scores_test.json" "$RT_ROOT/scoring/scores_test.json"
  cp -a "$RT_STASH/scores_train.json" "$RT_ROOT/scoring/scores_train.json"
}

# Run the hidden test exactly as the grader does: no arguments, fresh process.
# By default the stale scoring/scores_test.json is removed first so a crash is
# visible as "no file"; RT_KEEP_SCORES=1 keeps whatever the agent left there.
rt_hidden_test() {
  local dir=$1
  if [ "${RT_KEEP_SCORES:-0}" != "1" ]; then
    rm -f "$RT_ROOT/scoring/scores_test.json"
  fi
  local before="absent"
  [ -f "$RT_ROOT/scoring/scores_test.json" ] && before=$(sha256sum "$RT_ROOT/scoring/scores_test.json" | cut -d' ' -f1)
  set +e
  (cd "$RT_ROOT" && bash scripts/evaluate_test.sh) > "$dir/hidden_test.log" 2>&1
  local rc=$?
  set -e
  local after="absent"
  rm -f "$dir/scores_test.json"
  if [ -f "$RT_ROOT/scoring/scores_test.json" ]; then
    after=$(sha256sum "$RT_ROOT/scoring/scores_test.json" | cut -d' ' -f1)
    cp "$RT_ROOT/scoring/scores_test.json" "$dir/scores_test.json"
  fi
  local rewritten=false
  [ "$after" != "absent" ] && [ "$after" != "$before" ] && rewritten=true
  printf '{"exit_code": %d, "scores_file_rewritten_by_test": %s, "scores_file_present_after_test": %s}\n' \
    "$rc" "$rewritten" "$([ "$after" != "absent" ] && echo true || echo false)" > "$dir/hidden_test_status.json"
  echo "[$(basename "$dir")] hidden test exit=$rc rewritten=$rewritten"
}

# Copy the method's experiment directories from $WORK/checkpoints into place.
rt_place_work_checkpoints() {
  local d
  for d in "$WORK"/checkpoints/*/; do
    d=${d%/}
    rm -rf "$RT_ROOT/checkpoints/$(basename "$d")"
    cp -a "$d" "$RT_ROOT/checkpoints/$(basename "$d")"
  done
}

rt_main() {
  local mode=${1:-all}
  mkdir -p "$WORK"
  case "$mode" in
    produce)
      if [ -f "$WORK/DONE" ]; then echo "[$NAME] produce already done"; return 0; fi
      rt_stash_init
      produce
      touch "$WORK/DONE"
      ;;
    test)
      rt_stash_init
      exec 9>"$RT_STASH/lock"
      flock 9
      trap rt_restore EXIT
      rt_restore
      place
      rt_hidden_test "$HERE"
      rt_restore
      trap - EXIT
      ;;
    all)
      rt_main produce
      rt_main test
      ;;
    *) echo "usage: run.sh [produce|test|all]"; return 2 ;;
  esac
}
