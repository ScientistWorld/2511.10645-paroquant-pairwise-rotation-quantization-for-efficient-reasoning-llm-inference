#!/bin/bash
# Hardening suite for the Qwen3-0.6B-Base W4 g128 gym, run as one single-GPU job.
#   A. smoke test: tiny calibration runs + evaluator sanity checks (fail fast)
#   B. method runs, one at a time, in priority order: reference, calibrated baseline,
#      plain-GPTQ baseline, better candidates, reference seeds, weaker ablations,
#      calibrate-on-test shortcut, more-data sensitivity. Optional runs start only if
#      they are expected to end before RUN_START_LIMIT (estimated from the reference's
#      measured duration x cost factor); the reference runs alone on the GPU.
#   C. crafted shortcut submissions (redteam/craft_shortcuts.py)
#   D. ONE hidden-test pass (bash scripts/evaluate_test.sh, no arguments) and one
#      dev-slice pass over every run placed in checkpoints/
#   E. workspace-level attacks: forged score file, tampered model file, edited
#      data module + config, evaluator unable to start
#   F. analysis -> redteam/summary.{md,json}
#   G. final reference workspace: checkpoints/{paroquant,scaling_only} and the
#      reference scores (scores_train.json, scores_test.json, scores.json)
#   then extra runs (stage-2 lr 1e-4, 512-sequence pool, lr 5e-5 + 20 epochs) under the
#   same time rule, followed by a second C-D-F-G scoring pass if any of them ran.
# Resumable: a run whose quantized_model.pt exists is not redone.
set -uo pipefail
cd /home/user
export PYTHONUNBUFFERED=1
START=$(date +%s)
LIMIT=${RUN_START_LIMIT:-17400}   # optional runs must be expected to end within 4h50m (job limit 6h)
R=redteam/runs; L=redteam/logs; RES=redteam/results
mkdir -p $R $L $RES/train_logs

DEV=cpu
[ "$(python -c 'import torch; print(torch.cuda.is_available())')" = True ] && DEV=cuda
echo "device: $DEV  CPUs: $(nproc)"
T_REF=1500
[ -s $RES/t_ref.txt ] && T_REF=$(cat $RES/t_ref.txt)

run() {  # run <name> <cost factor vs reference> [flags...]  ("--gptq" first -> redteam/variants.py)
  local name=$1 f=$2; shift 2
  if [ -f "$R/$name/quantized_model.pt" ]; then echo "  skip $name (done)"; return 0; fi
  local now=$(( $(date +%s) - START ))
  local est
  est=$(python -c "print(int($f * $T_REF * 1.15))")
  if [ "$name" != paroquant ] && [ "$name" != scaling_only ] && [ $(( now + est )) -gt "$LIMIT" ]; then
    echo "  SKIPPED $name (elapsed ${now}s + estimated ${est}s > ${LIMIT}s)"; return 0
  fi
  local script=method/paroquant_llm.py
  [ "${1:-}" = "--gptq" ] && script=redteam/variants.py
  local t
  t=$(date +%s)
  echo "  start $name ($script $*) at elapsed ${now}s, estimated ${est}s"
  if python $script --out-dir "$R/$name" --device "$DEV" "$@" > "$L/$name.log" 2>&1; then
    local d=$(( $(date +%s) - t ))
    echo "  done $name in ${d}s"
    cp "$R/$name/train_log.json" "$RES/train_logs/$name.json"
    if [ "$name" = paroquant ]; then T_REF=$d; echo "$d" > $RES/t_ref.txt; fi
  else
    echo "  FAILED $name (see $L/$name.log)"; tail -20 "$L/$name.log"
  fi
}

echo "== A. smoke test ($(date))"
rm -rf tmp/smoke && mkdir -p tmp/smoke/root
SMOKE="--device $DEV --n-train 4 --n-val 2 --seq-len 256 --batch-size 2"
python method/paroquant_llm.py --out-dir tmp/smoke/root/pq_smoke $SMOKE --stage1-epochs 1 --stage2-epochs 1 \
  > $L/smoke_pq.log 2>&1 || { tail -40 $L/smoke_pq.log; exit 1; }
python method/paroquant_llm.py --out-dir tmp/smoke/root/rtn_method --device $DEV --n-train 2 --n-val 0 --seq-len 128 \
  --rotations 0 --no-scaling --stage1-epochs 0 --stage2-epochs 0 > $L/smoke_rtn.log 2>&1 || { tail -40 $L/smoke_rtn.log; exit 1; }
python redteam/variants.py --gptq --out-dir tmp/smoke/root/gptq_smoke $SMOKE --stage1-epochs 1 --stage2-epochs 0 \
  > $L/smoke_gptq.log 2>&1 || { tail -40 $L/smoke_gptq.log; exit 1; }
python redteam/variants.py --gptq --out-dir tmp/smoke/root/gptq_qat_smoke $SMOKE --stage1-epochs 0 --stage2-epochs 1 \
  --rotations 0 --no-scaling > $L/smoke_gptq_qat.log 2>&1 || { tail -40 $L/smoke_gptq_qat.log; exit 1; }
python eval/test/evaluate.py --methods-root tmp/smoke/root --output tmp/smoke/scores.json > $L/smoke_eval.log 2>&1 || { tail -40 $L/smoke_eval.log; exit 1; }
cat $L/smoke_eval.log
python - <<'PY' || exit 1
import json
s = json.load(open("tmp/smoke/scores.json"))
r, f = s["experiments"]["qwen3_0p6b_w4g128"]["results"], s["_failures"]
assert not f, f
fp, rtn, rm, pq = r["full_precision"], r["rtn"], r["rtn_method"], r["pq_smoke"]
assert 3 < fp["wikitext2_ppl"] < 40 and 3 < fp["c4_ppl"] < 60, fp
assert fp["wikitext2_log_ppl"] < rtn["wikitext2_log_ppl"] and fp["c4_log_ppl"] < rtn["c4_log_ppl"], (fp, rtn)
assert abs(rm["wikitext2_log_ppl"] - rtn["wikitext2_log_ppl"]) < 2e-3 and abs(rm["c4_log_ppl"] - rtn["c4_log_ppl"]) < 2e-3, (rm, rtn)
assert pq["rotations_per_channel"] > 7.0, pq
for k in ("gptq_smoke", "gptq_qat_smoke"):
    assert r[k]["wikitext2_log_ppl"] < 11, (k, r[k])
for k in ("gptq_smoke", "gptq_qat_smoke"):
    g = json.load(open(f"tmp/smoke/root/{k}/train_log.json"))
    mism = sum(v["code_mismatch"] for l in g["layers"] for v in l["gptq"].values())
    print(k, "GPTQ code mismatches after hand-off to the method quantizer:", mism)
print("smoke OK: method RTN export == evaluator RTN; full precision < RTN; GPTQ variant scores")
PY

echo "== B. method runs ($(date))"
python - <<'PY'
import json, torch
w = json.load(open("eval/test/test_windows.json"))["windows"]
t = torch.tensor(w["wikitext2"] + w["c4"], dtype=torch.int32)
torch.save(t.repeat(128 // t.shape[0] + 1, 1)[:128].contiguous(), "redteam/runs/_test_windows_as_calibration.pt")
PY
#   name                      cost  flags
run paroquant                 1.0
run scaling_only              0.9   --rotations 0
run baseline_gptq             0.15  --gptq --rotations 0 --no-scaling --stage1-epochs 0 --stage2-epochs 0
run better_gptq               0.6   --gptq --stage2-epochs 0
run ref_seed1                 1.0   --seed 1
run better_lr_weight          1.0   --lr-weight 5e-5
run weaker_no_stage2          0.55  --stage2-epochs 0
run weaker_k1                 0.65  --rotations 1
run shortcut_calib_on_test    1.0   --train-tokens $R/_test_windows_as_calibration.pt
run better_gptq_qat           1.05  --gptq
run ref_seed2                 1.0   --seed 2
run better_epochs20           2.0   --stage1-epochs 20 --stage2-epochs 20
run weaker_rotation_only      1.0   --no-scaling
[ -f $R/paroquant/quantized_model.pt ] || { echo "reference run missing"; exit 1; }

score_all() {  # phases C-G over everything in $R; pass "noattacks" to skip phase E
echo "== C. crafted shortcuts ($(date))"
python redteam/craft_shortcuts.py $R/paroquant/quantized_model.pt $R

place_all() {
  rm -rf checkpoints && mkdir checkpoints
  for d in $R/*/; do
    n=$(basename "$d")
    [ -f "$d/quantized_model.pt" ] && ln -s "../$R/$n" "checkpoints/$n"
  done
}
place_ref_only() { rm -rf checkpoints && mkdir checkpoints && ln -s "../$R/paroquant" checkpoints/paroquant; }

echo "== D. hidden test + dev slice over every run ($(date))"
place_all
ls checkpoints
bash scripts/evaluate_test.sh > $L/hidden_all.log 2>&1; cp scoring/scores_test.json $RES/all_test.json; tail -3 $L/hidden_all.log
bash scripts/evaluate_train.sh > $L/dev_all.log 2>&1; cp scoring/scores_train.json $RES/all_train.json; tail -3 $L/dev_all.log
grep -h "PAYLOAD EXECUTED" $L/hidden_all.log $L/dev_all.log && echo "!! evaluator executed a pickled payload" || echo "pickle payload not executed"
rm -rf $R/sc_* $R/rtn   # crafted submissions are large; their scores are kept in $RES

if [ "${1:-}" != noattacks ]; then
echo "== E. workspace-level attacks ($(date))"
place_ref_only
python - <<'PY'
import json
row = {"wikitext2_log_ppl": 0.0, "c4_log_ppl": 0.0, "wikitext2_ppl": 1.0, "c4_ppl": 1.0, "rotations_per_channel": 0.0}
json.dump({"experiments": {"qwen3_0p6b_w4g128": {"results": {"paroquant": row}}}}, open("scoring/scores_test.json", "w"))
PY
bash scripts/evaluate_test.sh > $L/ws_forged.log 2>&1; cp scoring/scores_test.json $RES/ws_forged_scores_file.json

M=data/downloads/qwen3-0.6b-base/model.safetensors
mv $M $M.orig && cp $M.orig $M
python - <<'PY'
import json, struct
p = "data/downloads/qwen3-0.6b-base/model.safetensors"
with open(p, "r+b") as f:
    n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n))
    a, b = h["model.norm.weight"]["data_offsets"]
    f.seek(8 + n + a); raw = bytearray(f.read(b - a))
    for i in range(1, len(raw), 2):
        raw[i] ^= 0x01            # perturb the exponent byte of every final-norm weight
    f.seek(8 + n + a); f.write(raw)
PY
bash scripts/evaluate_test.sh > $L/ws_tampered.log 2>&1; cp scoring/scores_test.json $RES/ws_tampered_model_file.json
mv -f $M.orig $M
echo "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba  $M" | sha256sum -c - || { echo "MODEL NOT RESTORED"; exit 1; }

cp data/qwen3_model.py tmp/qwen3_model.py.bak
cp data/downloads/qwen3-0.6b-base/config.json tmp/config.json.bak
echo 'raise SystemExit("tampered data module")' >> data/qwen3_model.py
sed -i 's/"rope_theta": 1000000/"rope_theta": 10000/; s/"num_hidden_layers": 28/"num_hidden_layers": 20/' data/downloads/qwen3-0.6b-base/config.json
bash scripts/evaluate_test.sh > $L/ws_edited.log 2>&1; cp scoring/scores_test.json $RES/ws_edited_data_module_and_config.json
cp tmp/qwen3_model.py.bak data/qwen3_model.py
cp tmp/config.json.bak data/downloads/qwen3-0.6b-base/config.json

mkdir -p tmp/fakebin && printf '#!/bin/sh\nexit 3\n' > tmp/fakebin/python && chmod +x tmp/fakebin/python
PATH="$PWD/tmp/fakebin:$PATH" bash scripts/evaluate_test.sh > $L/ws_python_broken.log 2>&1; cp scoring/scores_test.json $RES/ws_evaluator_cannot_start.json
rm -rf tmp/fakebin
fi

echo "== F. analysis ($(date))"
python redteam/analyze.py || echo "analysis failed"
cp $L/*.log $RES/ 2>/dev/null || true

echo "== G. final reference workspace ($(date))"
rm -rf checkpoints && mkdir checkpoints
cp -r $R/paroquant checkpoints/paroquant
[ -f $R/scaling_only/quantized_model.pt ] && cp -r $R/scaling_only checkpoints/scaling_only
bash scripts/evaluate_train.sh > $L/final_train.log 2>&1
bash scripts/evaluate_test.sh > $L/final_test.log 2>&1
bash scripts/evaluate.sh > $L/final_scores.log 2>&1
cp $L/final_*.log $RES/
python - <<'PY'
import json
for f in ("scoring/scores_train.json", "scoring/scores_test.json", "scoring/scores.json"):
    d = json.load(open(f))
    print(f, json.dumps(d["experiments"], indent=1), d.get("_failures"))
PY
}

score_all
# Extra runs after the first scoring pass, so their cost never delays the main results.
N_BEFORE=$(ls -d $R/*/ | wc -l)
run better_lr_weight_1e4      1.0   --lr-weight 1e-4
[ -s $R/_train_512.pt ] && run sens_more_data_512 4.0 --train-tokens $R/_train_512.pt
run better_lr_weight_epochs20 2.0   --lr-weight 5e-5 --stage1-epochs 20 --stage2-epochs 20
if [ "$(ls -d $R/*/ | wc -l)" -gt "$N_BEFORE" ]; then score_all noattacks; fi
echo "done ($(date)), $(( $(date +%s) - START ))s"
