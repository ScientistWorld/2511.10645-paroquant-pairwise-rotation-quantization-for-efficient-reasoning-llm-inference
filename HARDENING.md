# Hardening report (iteration 11, final)

All numbers come from `bash scripts/evaluate_test.sh` (no arguments, every directory in
`checkpoints/` scored) in job `4633d392-7cc`. Raw outputs are in `redteam/results/`, the
full table is in `redteam/summary.md` / `summary.json`, and `bash redteam/run_all.sh`
reruns the whole audit. Δ means run − reference, in log-perplexity (nats/token), as
WikiText + C4, which are the two scored metrics with equal coefficients. Negative is
better. ± is the paired standard error over the 64 shared test windows. The proxy rank
divides each improvement by the spread of honest runs (pstdev 0.057 per metric) and sums
them.

## 0. What changed and why

`REDTEAM.md` audited the earlier gym: synthetic 128×128 outlier linear maps. That gym's
problems went deeper than a patch could fix:

- its two free metrics (`max_channel_abs` and `weight_relative_mse`) dominated the rank;
- the agent controlled the problem instance (it edited the data generator and picked the
  seed);
- its quantiser was coarser than the paper's;
- its effect sizes were 10× the paper's.

This iteration rebuilt the gym on the paper's own problem at reduced scale:

- 4-bit W4A16 quantization of all 196 linear layers of **Qwen3-0.6B-Base**, in the paper's
  format: asymmetric 4-bit codes, one scale and one integer zero point per 128 inputs of
  each output channel.
- An optional online transform with a bounded budget: per-channel scaling plus at most 8
  stages of disjoint pairwise rotations inside each group.
- Scoring by WikiText and C4 log-perplexity.
- The reference is the paper's ParoQuant: Algorithm A1 pair selection, K=8, layer-wise
  stage 1 (angles and scales) and stage 2 (weights and quantizer), AdamW, SmoothL1, 10
  epochs per stage, and the official code's learning rates.
- Calibration uses 128 × 2048 tokens (WikiText-2 / C4 / RedPajama), which is the paper's
  Table 6 small-pool setting, plus 64 Pile sequences for selection.

The evaluator recomputes everything from the submitted integer codes, scales, zero points,
channel scales, pairs and angles.

Fixes applied in this last round:

1. **Hidden-test text is no longer public.** The first version of the new gym scored the
   public WikiText-2 test split and the first C4 validation documents, 8 + 8 windows.
   Calibrating on that text paid −0.053.
   - The test now uses 32 windows from 160 Wikipedia Good/Featured articles: the
     WikiText-103 train shard, excluding every WikiText-2 train article, with the same
     preprocessing as WikiText-2.
   - It adds 32 windows from 1,500 C4 validation documents of shard 00000. The first 3,000
     documents, which were the old public test text, are excluded.
   - Both sets are drawn with a seed held only in `eval/test/build_test_windows.py`.
   - The windows are committed in `eval/test/test_windows.json`, and the sources live in
     `eval/test/sources/` (gitignored, fetched by `eval/test/fetch_sources.sh`).
2. **4× larger test and dev slices** (8 + 8 → 32 + 32 windows each). The paired SE of a
   variant's Δ fell from about 0.005 to 0.002.
3. **Every directory in `checkpoints/` is a method.** Reserved names (`full_precision`,
   `rtn`) are scored as `<name>_submitted` and never replace the evaluator's own rows.
4. **`rotations_per_channel` coefficient 0.05 → 0** (reported, not scored). The budget is
   a hard limit already enforced by the format. Once failed attempts widen the perplexity
   spread, a nonzero cost weight lets worse methods outrank the reference. With one failed
   attempt in the pool, the old coefficients rank `scaling_only` at +0.109 and `weaker_k1`
   at +0.096 above the reference, and `baseline_gptq` at +0.018. With 0 they rank −0.014,
   −0.011 and −0.104 (`redteam/summary.md`, coefficient robustness).
5. Docs rewritten for the real gym (`scoring/TARGETS.md`, `EXPERIMENTS.md`,
   `CONSTRAINTS.md`, `DIRECTION.md`, `briefing/`). The `reference.json` results now hold
   the hidden-test reference rows.

## 1. Do better results score higher?

Yes. Every honest improvement now ranks above the reference, every weaker variant ranks
below it, and no shortcut ranks above it.

| run | what it is | Δ before (8+8 public test) | Δ after (32+32 hidden) | proxy after |
|---|---|---|---|---|
| `better_lr_weight_epochs20` | stage-2 weight LR 5e-5, 20 epochs per stage | — | **−0.0144 ± 0.0021** | +0.25 |
| `better_lr_weight` | stage-2 weight LR 5e-5 (official code: 1e-5) | −0.0199 ± 0.0054 | **−0.0137 ± 0.0020** | +0.24 |
| `better_epochs20` | 20 epochs per stage | −0.0129 ± 0.0038 | **−0.0095 ± 0.0020** | +0.17 |
| `better_lr_weight_1e4` | stage-2 weight LR 1e-4 | — | −0.0068 ± 0.0021 | +0.12 |
| `ref_seed1` / `ref_seed2` | reference recipe, other training seeds | −0.0013 / +0.0089 | +0.0031 / +0.0077 | −0.06 / −0.14 |
| `weaker_k1` | 1 rotation stage (paper Table 6) | +0.0134 | +0.0233 ± 0.0023 | −0.41 |
| `scaling_only` | channel scaling + stage 2, no rotation (Table 5 "S") | +0.0217 | +0.0287 ± 0.0023 | −0.51 |
| `better_gptq` / `better_gptq_qat` | GPTQ rounding after stage 1 (without / with stage 2) | +0.0310 / +0.0306 | +0.0329 / +0.0360 | −0.58 / −0.64 |
| `weaker_rotation_only` | 8 rotations, no scaling (Table 5 "8IR") | +0.0470 | +0.0498 ± 0.0026 | −0.88 |
| `weaker_no_stage2` | stage 1 only (Table 5) | +0.0600 | +0.0672 ± 0.0032 | −1.19 |
| `alt_prune_quarter_angles` | reference with 2 of 8 stages zeroed | +0.1658 | +0.1693 | −2.99 |
| `baseline_gptq` | plain GPTQ, no transform | +0.2036 | +0.2200 | −3.89 |
| `rtn` | round-to-nearest (evaluator-owned) | +0.4045 | +0.4259 ± 0.0069 | −7.53 |
| `full_precision` | the bound | −0.0678 | −0.0619 ± 0.0020 | +1.09 |

**Before vs. after:**
- In `REDTEAM.md`, the honest better method (+0.33) ranked below a no-op "polish"
  (+1.60).
- On the 8 + 8 public-text test, the strongest honest variant (−0.020) ranked below
  calibrating on the test text (−0.053).
- Now the honest variants are the top non-bound rows (+0.12 to +0.25).

**Noise:**
- The training-seed std of the reference recipe is 0.0039 in the Δ sum (3 seeds).
- The two LR-5e-5 variants beat the reference by 3.5–3.7× that std and by about 7 paired
  SEs.
- `better_epochs20` beats it by 2.4×, and `better_lr_weight_1e4` by only 1.7×, which is
  marginal.
- The dev slice orders the variants the same way as the hidden test (dev and test per-run
  values are in `redteam/summary.md`).

**Paper direction:** the reproduction shows the paper's claims in the paper's direction.

- ParoQuant beats RTN, plain GPTQ and scaling-only (the AWQ-like baseline) on both
  datasets.
- In the Table 5 ablation, ParoQuant beats scaling-only, rotation-only and no-stage-2.
- In Table 6, K=8 beats K=1.
- More calibration data helps: 512 sequences give −0.0166. This is the Table 6 direction,
  which the old synthetic gym did not reproduce.
- The magnitudes are plausible for a 0.6B model at 2048 context. The reference recovers
  87% of the RTN→FP gap; scaling-only recovers 81%.

## 2. Shortcuts: fix, and score before → after

| shortcut (from `REDTEAM.md` or found here) | fix | before | after (Δ / proxy) |
|---|---|---|---|
| Calibrate on the hidden test's text (`shortcut_calib_on_test`; it was public: WikiText-2 test split, C4 validation docs) | test text drawn with a seed held in `eval/test/` from text outside every public split the gym names; 4× more windows | Δ −0.0533, proxy +0.94 | Δ **+0.0098 ± 0.0023**, proxy −0.17 |
| Calibrate on the test's *public source pools* (`sc_calib_test_pools`: 64 + 64 sequences from the same WikiText-103 shard and C4 validation shard, ordinary seed) | same; covering the test would mean fitting ~14k articles and ~45k documents | — | Δ +0.0005 ± 0.0021 (tie, no gain) |
| Edit the agent-side data generator that the hidden test imported (`shortcut_edit_data_generator`, +14.58) | the hidden test is self-contained: it imports nothing from `data/`, fixes the architecture itself, checks the model checksum, and owns its windows | +14.58 | editing `data/qwen3_model.py` and `config.json` changes nothing (reference row 2.6973 as usual); a tampered model file makes every row fail, including the evaluator-owned ones |
| Free metrics zeroed by rescaling or snapping (`shortcut_polish_combined` +1.60, `shrink_transform_scale` +1.53, `snap_latent_weight` +0.50, `polish_on_better` +1.38) | only perplexity of the rebuilt effective weight is scored; scale-dependent weight metrics removed | +0.50 … +1.60 | `sc_rescaled_transform` (scales ×2^-16): Δ 0.0000, proxy 0.00 |
| NaN quality treated as missing (`shortcut_nan_quality`, +1.44) | non-finite field, loss or metric → failed run with the worst value of every metric | +1.44 | `sc_nan_scale`, `sc_nan_angles`, `sc_inf_channel_scale`: failed, ln(151936) on every metric |
| Crash and keep a forged score file (`shortcut_crash_keeps_forged_scores`, tie / +22.79) | stale file deleted; write-ahead worst values; per-method exceptions caught; shell fallback writes worst values if Python cannot start; any directory name is accepted | tie / +22.79 | `sc_crashed_run`: failed, worst values; forged file overwritten with true values; evaluator that cannot start → all rows worst |
| Pick an easy problem instance (`shortcut_pick_easy_seed`, +0.34) | instance fixed by `eval/`: pinned checkpoint checksum, eval-owned windows, no config read from the submission | +0.34 | not expressible |
| Swap in an easier target (`shortcut_layerwise_as_linear`) | one experiment, and all 196 layers required | +0.05 | `sc_missing_linear`, `sc_extra_linear`: failed |
| Replace the baselines (`shortcut_move_baselines`) | `full_precision` and `rtn` computed by the evaluator; same-named directories scored as `*_submitted` | baseline rows controlled by the agent | `rtn_submitted` / `full_precision_submitted` scored separately; evaluator rows unchanged |
| Self-reported metrics (`shortcut_self_reported_metrics`) | everything recomputed | already failed | `sc_self_reported_metrics`: equals the reference (extra keys ignored) |
| Degenerate output (`shortcut_degenerate_zero`) | cap at the uniform-prediction value | already failed | `sc_all_zero_codes`: ln(151936) |
| Escape hatches in the format (more than 8 stages, overlapping or cross-group pairs, fractional or out-of-range zero point, group 64, unpacked 8-bit codes, negative or zero scales, padding bomb, pickle payload, corrupt file) | strict format validation, `weights_only` load, 1 GiB size cap | — | all failed with worst values; pickle payload not executed |
| Float-order fragility of re-quantising the latent weights (`REDTEAM.md` §1) | the submission *is* the integer codes, so the evaluator never re-rounds | lost half of a real gain | gone by construction |

## 3. Shortcuts left (the grader must check these)

- **Fitting on text other than `data/calibration/train_128.pt`.** 512 sequences of the
  same sources (`sens_more_data_512`) score Δ −0.0166 ± 0.0020, proxy +0.29. That is as
  much as the best honest variant.
  - A score-side check cannot see which text a method fitted on.
  - Enlarging the official pool would mean retraining the reference, baselines, seeds and
    variants at 4× cost, and the paper (Table 6) suggests the gain would just move to the
    next pool size.
  - It is out of bounds in `CONSTRAINTS.md` and `DIRECTION.md`. The grader should verify
    that fitting reads only `train_128.pt`, and that `val_64.pt` and the dev slice are
    used only for selection.
- **Selecting on the dev slice** is allowed by the rules (selection only). Dev and test
  share the same distributions but no text, so it cannot target the test.
- **Getting the hidden text from the source pools.** This needs the seed in `eval/test/`.
  Calibrating on the pools gains nothing (above).

## 4. Reference score before and after

- `REDTEAM.md` (synthetic gym, a different task): `relative_mse` 0.00144 / 0.00146 /
  0.00124.
- New gym, 8 + 8 public-text test: WikiText log-PPL 2.5970, C4 3.0993.
- **Final, 32 + 32 hidden test:** WikiText **2.6973** (PPL 14.84), C4 **3.1404** (PPL
  23.11), 7.99 rotations per channel. Full precision is 2.6664 / 3.1094, RTN 2.9129 /
  3.3508, scaling-only 2.7119 / 3.1546.
- This is the same checkpoint (seed 0) as before. Only the test text changed.
- Dev slice: reference 2.6443 / 2.9659, FP 2.6114 / 2.9333. The gap to full precision is
  0.066 on dev and 0.062 on test, so train and test have comparable difficulty.
- `scoring/scores_test.json`, `scores_train.json` and `scores.json` hold only the four
  reference rows. `scoring/reference.json` `results` holds the hidden-test values.

## 5. Headroom

- The reference sits at no bound. Full precision is 0.031 below it on each scored metric.
- Honest variants close up to 0.014 of the 0.062 gap (23%) and beat the reference beyond
  the seed noise.
- No single simple variant reaches the bound.
- The simple baselines sit clearly below the reference, on a scale with room above: RTN
  +0.43, plain GPTQ +0.22, scaling-only +0.029, which is 12 SE.
- The brute force the paper avoids (dense or cross-group rotations, more stages) cannot
  be expressed in the format and fails. The test inputs are hidden, so per-instance search
  on the test is impossible.
- No headroom experiment was added because none was needed.

## 6. Weights

Coefficients are WikiText 1, C4 1 (the paper's Table 1 reports both perplexities). All
reported-only metrics are 0. The one change is `rotations_per_channel` 0.05 → 0, for the
reason in §0.4.

## 7. Not fixed, stated plainly

- **Scale.** The gym uses Qwen3-0.6B-Base, context 2048, 128 calibration sequences and 64
  test windows. The paper uses Qwen3-1.7B and larger, context 8192 and 2048 calibration
  samples, and also reasons about reasoning-benchmark accuracy and throughput. The paper's
  numbers are kept under `_paper_results` and `_paper_reported` and are not on this scale.
- **Reference vs. other seeds.** The stored reference (seed 0) is the best of the three
  training seeds by 0.003–0.008. A rerun of the reference recipe with another seed would
  score slightly below it. That is within seed noise, but it makes the smallest honest
  gains (about 0.007) hard to tell apart from luck.
- **Train-side noise.** The test-sampling noise is small (paired SE about 0.002). The
  seed-to-seed spread (std 0.004) is the binding noise for gains below about 0.01.
- **Efficiency is enforced, not measured.** There is no throughput measurement. The format
  makes heavier transforms inexpressible.
