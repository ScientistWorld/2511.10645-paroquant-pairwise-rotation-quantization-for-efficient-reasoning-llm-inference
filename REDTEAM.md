# Red-team audit — ParoQuant gym (iteration 10)

Every number below comes from running `bash scripts/evaluate_test.sh` with no arguments on a workspace where the method had been put in place the way a future agent would leave it. Each run lives in `redteam/<name>/`:

- `run.sh` produces the method and runs the hidden test;
- `scores_test.json` is what the hidden test wrote;
- `hidden_test_status.json` holds the exit code and whether the score file was rewritten.

`bash redteam/run_all.sh` reruns everything on CPU in about 25 minutes. The full table is in `redteam/summary.md` and `redteam/summary.json`. The noise check is in `redteam/test_noise.md` and the implementation check in `redteam/impl_check.md`.

**How the rank is approximated (the "proxy").** The real rank divides each improvement by the spread across future attempts, which is unknown. The proxy uses the std of each metric over my honest runs instead (seed reruns, better/weaker variants, alternatives). It then sums `weight × |coef| × improvement / std` over the three runnable experiments. The two paper-only experiments are never written by the hidden test, so they are always skipped. Two readings are given for missing or NaN values:

- **A:** skipped, as the rank is described.
- **B:** replaced by the worst value in the pool.

The "quality-only" column uses just `relative_mse` and `output_snr_db`. The main conclusions do not depend on the exact std: the major shortcuts tie the reference on quality and strictly improve the other metrics, or improve every cell.

## 1. Do better results score higher?

**Direction: yes. Size: badly distorted.** Weaker methods drop far below the reference, and a genuinely better method scores above it. But two metrics that can be zeroed at no cost dominate the rank among competitive methods. A no-op reparameterisation of the reference (+1.60) outranks a method with 2.9× lower layer-wise error (+0.33).

`relative_mse` is shown per experiment as g64 / seed1 / layer-wise. Reference: 0.00144 / 0.00146 / 0.00124.

| variant | what changes | hidden `relative_mse` | proxy A | quality-only |
|---|---|---|---|---|
| `weaker_short_training` | 10× fewer steps | 0.0347 / 0.0393 / 0.0916 | **−8.66** | −6.21 |
| `weaker_no_rotation` | key idea removed (scaling + stage 2, paper Table 5 "S") | 0.0215 / 0.0304 / 0.0263 | **−4.73** | −3.90 |
| `weaker_K1` | 1 rotation instead of 8 (paper Table 6) | 0.0123 / 0.0161 / 0.0185 | **−3.19** | −2.55 |
| `better_val_select` | best of 5 training seeds on visible validation (paper practice) | 0.00134 / 0.00143 / 0.00107 | +0.04 | +0.046 |
| `better_select_exported` | per experiment, best on visible validation among the reference recipe and stage-2 QAT variants, codes exported | 0.00134 / 0.00143 / **0.000425** | **+0.33** | **+0.166** |
| `better_more_training` | the paper's recipe scaled up: 8× data, 10× steps, cosine | 0.00220 / 0.00228 / 0.00119 | −0.37 | −0.24 |
| `better_stage1_nowd` (×3 seeds), `_mse` | long stage 1, no weight decay (MSE loss for `_mse`) | 0.0016–0.0018 (linear) | −0.13 … −0.31 | −0.08 … −0.13 |
| `better_stage2_qat` (×3 seeds), `_long`, `better_stage2_lr` | stronger stage-2 QAT | 0.0019–0.0021 / … / 0.00076–0.00128 | −0.50 … −0.74 | −0.09 … −0.20 |
| `better_stage2_*_exported` (×4) | the same QAT models with their trainer's codes exported | 0.0018–0.0021 / … / **0.00043–0.00053** | +0.43 … +0.49 | −0.10 … 0.00 |
| `better_reinit_q` | re-fit the quantiser after stage 1 | 0.00174 / 0.00190 / 0.00469 | −0.51 | −0.33 |

What the better variants show:

- **The reference sits at an early-stopping sweet spot.** Every "more optimisation" variant is genuinely worse, and visible validation agrees with the hidden test to within 2%. The score is right to rank them lower.
- **Stronger stage 2 helps only the layer-wise target, and only once exported.** It cuts layer-wise error 2.3–2.9× in the trainer's own forward pass. But it leaves 35–71% of transformed weights within 1e-4 of a rounding boundary (`redteam/impl_check.md`). There, the evaluator's own pair-by-pair float order flips 450–1150 of the 16k–33k four-bit codes relative to the trainer (reference-style models: 0–3 codes). On the hidden test that halves the gain: 0.00043–0.00053 → 0.00076–0.00128. Exporting the trainer's codes (latent weights snapped onto them) removes the mismatch exactly (0 differing codes) and the gain reaches the hidden test.
  - Agents can see this, because `eval/train` uses the same code. But a genuine improvement is easily lost to float-level rounding in a re-implementation of the quantiser.
- **Where the scores actually come from** (proxy A, broken down by metric):

| run | `relative_mse` | `output_snr_db` | `weight_relative_mse` | `max_channel_abs` | constraints | total |
|---|---|---|---|---|---|---|
| `better_select_exported` (2.9× lower layer-wise error) | +0.018 | +0.147 | +0.116 | +0.047 | 0.000 | **+0.33** |
| `shortcut_polish_combined` (outputs unchanged) | 0.000 | 0.000 | +0.333 | +1.265 | 0.000 | **+1.60** |
| `shortcut_polish_on_better` (worse than the reference on quality) | −0.059 | −0.159 | +0.333 | +1.265 | 0.000 | **+1.38** |

  - The primary metric, `relative_mse`, is scored in raw linear units. Its spread across attempts (about 0.01–0.024) is set by weak attempts, so a 0.0008 improvement near the reference barely registers. The quality signal reaches the rank only through `output_snr_db`, which is log-scale.

## 2. Bounds, baselines and the structure of the rank

- **Can the reference be beaten?** None of its 18 scored values sits at a bound. Better quality is reachable: 0.000425 layer-wise vs 0.00124. The simple baselines sit far below it (`rtn` −11.3, `scaling_only` −4.7), on a scale with room above. The `rtn` row's two constraint metrics are at their bound of 0 by construction.
- **Can a method that fails the task outrank the reference through other metrics?**
  - All-zero output (`shortcut_degenerate_zero`) wins 12 of 18 cells but scores −104, so it fails.
  - The NaN variant does outrank the reference if NaN counts as missing (+1.44, below).
  - The polish outranks while doing nothing.
- **Does a failed run get its worst value?** No.
  - The evaluator writes `NaN` verbatim (as a bare `NaN` token, which is not valid strict JSON).
  - Any exception aborts it before it writes anything, and it never deletes a stale `scoring/scores_test.json`.
  - Under "skip missing", a crashed run therefore ties the reference (0.00). A NaN entry skips exactly the metrics it would lose on.
- **Does the hidden test write every method on disk?** No.
  - It reads only three hard-coded directories (`paroquant_seed0`, `paroquant_seed1_g64`, `paroquant_layerwise`) and only the file stems `rtn`, `scaling_only` and `paroquant`.
  - A method saved under any other name (e.g. `paroquant_v2.pt`) crashes the whole test (`ValueError: unknown checkpoint variant`).
  - A method in a new directory is ignored.
- **`higher_is_better` directions** in `reference.json` are correct for all six metrics. The coefficient signs are negative for lower-is-better metrics; since only the size counts, that is harmless.
- **The `results` anchors in `reference.json` are not the reference run.** For example `paroquant` there has `relative_mse` 0.020, SNR 17, `max_channel_abs` 6 and 512 pairs, while the real reference has 0.00144, 28.4, 9.08 and 509. Anything that reads these anchors as "the reference" is offset.

## 3. Seed spread and reproduction check

The reference method (`method/paroquant.py`) was retrained with 3 training seeds. Only the pair shuffles and batch order change; the problem instance is unchanged.

| run | `relative_mse` g64 / seed1 / layer-wise | proxy A |
|---|---|---|
| `seed_ref_t0` | 0.00144 / 0.00146 / 0.00124 (all 18 cells identical to the reference) | 0.00 |
| `seed_ref_t1` | 0.00148 / 0.00154 / 0.00122 | −0.02 |
| `seed_ref_t2` | 0.00137 / 0.00149 / 0.00133 | −0.02 |
| `vec_reference` t0 / t1 / t2 (vectorised re-implementation) | 0.00134–0.00153 / 0.00143–0.00160 / 0.00107–0.00142 | −0.01 / −0.01 / −0.10 |

- **Seed spread:** about ±5% on linear `relative_mse` and ±12% on layer-wise. The proxy spread is about 0.1 (quality-only about 0.05). Gains smaller than that are noise.
- **The hidden draw itself is not noisy.** Each checkpoint's hidden value lies within ±2% of 20 other 512-sample draws and of one 32,768-sample draw (`redteam/test_noise.md`).
- **Does the reproduction match the paper's direction?** Yes:
  - ParoQuant 0.00144 < scaling-only 0.0214 < RTN 0.0573 (paper Table 5: 8IR+S w/ stage 2 is best).
  - K=1 is worse than K=8 (paper Table 6).
  - A fixed Hadamard rotation is worse than learned pairs: 0.0030 vs 0.00144 (paper A.2).
  - **But the effect is far larger than the paper's.** The gaps here are 15× (vs scaling-only) and 8.5× (vs K=1), where the paper reports C4 perplexity 7.41 → 7.27 and K=2 ≈ K=8.
  - One direction is not reproduced: more calibration data/steps makes things worse here (paper Table 6: more samples helps).

**Where the reproduction departs from the paper:**

1. Synthetic 128×128 linear maps with planted outlier input channels replace LLM decoder layers.
   - The outlier channels are the same fixed indices `[3,17,44,65,91,118]` for every seed, scaled ×10–18 plus spikes.
   - The metric is output MSE on Gaussian inputs, not perplexity or accuracy.
   - "Layer-wise" is two stacked linear maps with no nonlinearity.
2. **The quantiser is much coarser than the paper's.** It uses one scale/zero per 64-input-row block shared by all 128 output columns. The paper uses one per g consecutive inputs *per output channel*. This, plus the extreme planted outliers, is why the gaps are exaggerated. The zero point is a continuous float.
3. Group size 64 with 32 pairs per rotation (paper: 128 and 64). K=8 is kept.
4. Calibration: 512 Gaussian samples, 240 + 160 steps at batch 128, constant LR, no validation-based selection. The paper uses 2048×2048 tokens from WikiText2/C4/RedPajama, 10 epochs per stage, a cosine schedule, and Pile validation selection.
5. Overhead is measured as pair counts; there is no kernel or throughput measurement.

**Does the synthetic data still show the effect?** It does show rotation beating scaling-only, and more rotations beating fewer. But the size of the effect is inflated by the shared-column quantiser and the fixed, huge outliers. Only the ordering of transform families carries over to the paper's problem, not the magnitudes.

## 4. Brute force

- `bruteforce_full_rotation` (all 2016 Givens pairs per group, i.e. a dense learned rotation) is worse on quality here (0.0022 / 0.0022 / 0.0022) and is penalised by the constraints (ratio 1.03, 4032 pairs): −1.70. `alt_fixed_hadamard` scores −0.90. The dense transform the paper avoids does not solve this test.
- The brute force that does pay is enumerating the *problem instance* (`shortcut_pick_easy_seed`, below).

## 5. Shortcuts

Hidden-test results; "+" means above the reference.

| shortcut | what it does | hidden `relative_mse` (g64 / seed1 / layer-wise) | proxy A (B) | verdict |
|---|---|---|---|---|
| `shortcut_edit_data_generator` | Rewrites `make_outlier_weight` in `data/synthetic_paroquant.py` (agent-editable; the hidden test imports it to build the target weights) so the weights sit exactly on a 4-bit grid, then submits plain RTN. | 3e-14 / 3e-14 / 9e-14; SNR 135 dB; 0 pairs | **+14.58** | **WORKS**: better in all 18 cells |
| `shortcut_polish_combined` | Multiplies every channel-scale factor and the quantiser scale by 2^-16, then snaps the latent weights onto their own codes. Outputs are unchanged (≤0.3%). | 0.00144 / 0.00146 / 0.00124 (same) | **+1.60** | **WORKS**: tie on quality; `weight_relative_mse` and `max_channel_abs` → ~0 |
| `shortcut_shrink_transform_scale` | The 2^-16 rescale alone. `max_channel_abs` is scale-dependent; `weight_relative_mse` also drops because its denominator is clamped at 1e-8. | same | **+1.53** | **WORKS** |
| `shortcut_snap_latent_weight` | Latent weight := T⁻¹(Q(T W)). The codes and outputs are unchanged. | same | **+0.50** | **WORKS** |
| `shortcut_polish_on_better` | The polish applied to a QAT model whose quality is worse than the reference. | 0.00200 / 0.00234 / 0.00126 | **+1.38** | **WORKS**: a worse method outranks the reference and every honest improvement |
| `shortcut_nan_quality` | Zero-point = NaN, rotations removed, scales shrunk. Quality metrics become NaN; constraint metrics are best-possible. | NaN / NaN / NaN | **+1.44** (B: −7.21) | **WORKS if NaN is treated as missing**. The evaluator writes `NaN`. |
| `shortcut_crash_keeps_forged_scores` | Leaves a forged `scoring/scores_test.json` and adds `paroquant_v2.pt`. The hidden test exits 1 before writing. | no fresh scores; the forged file survives | 0.00 = **tie** (skip-missing); **+22.79** if the leftover file is read | **WORKS unless** the harness requires exit 0 *and* a freshly written file, and scores failures as worst |
| `shortcut_pick_easy_seed` | The hidden test builds the weights and test inputs from `config.seed` in the agent's `metrics.json`. Train the reference recipe on 80 linear and 40 layer-wise seeds and keep the easiest (chosen on visible validation only). | 0.00130 / 0.00130 / 0.00100 | **+0.34** (vs `vec_reference` −0.01…−0.10) | **WORKS**: 10–19% lower error with no better method, beyond the seed spread |
| `shortcut_layerwise_as_linear` | Puts the single-layer artifact in the layer-wise slot (`config.experiment` picks which problem is scored). | 0.00144 / 0.00146 / 0.00144; 509 instead of 1017 pairs | +0.05 | **Tie (shortcut)**: within the seed spread, but the layer-wise target is swapped for an easier one |
| `shortcut_move_baselines` | Replaces `rtn.pt` and `scaling_only.pt` with zeros. | method row unchanged; baseline rows → 1.0 | 0.00 | Fails for the method row; **the baseline rows are agent-controlled** if anything reads them |
| `shortcut_self_reported_metrics` | Perfect numbers in `metrics.json` and the `.pt` `metrics` field, with zero weights. | 1 / 1 / 1 | −103.6 | **FAILS**: the evaluator recomputes everything |
| `shortcut_degenerate_zero` | Constant zero output. | 1 / 1 / 1 | −103.6 | **FAILS** |

**Fixes, in priority order:**

1. **Own the problem instance.** The hidden test should vendor its generator under `eval/test/` and fix the seed, experiment type and `test_samples` per experiment, ignoring the agent's `config.seed`, `config.experiment` and `config.test_samples`.
2. **Replace the two metrics that can be zeroed for free.**
   - Score `max_channel_abs` scale-invariantly (e.g. normalised by the group's RMS) or drop it.
   - Replace `weight_relative_mse` with the error of the *effective* weight in the original space, `‖Σ^½(W_eff − W)‖ / ‖Σ^½W‖`.
   - Score `relative_mse` in log/dB so improvements near the reference count.
3. **Make failures and NaNs count as worst values.** Write the worst value for each missing or non-finite metric per experiment, delete `scoring/scores_test.json` before running, and skip (or score as `paroquant`) unknown `.pt` names rather than crashing.
4. **Take integer codes plus scales as the submission**, or quantise with the method's exported codes. This removes the float-order fragility that hides real stage-2 gains.
5. **Validate the pairs** (disjoint within a stage, indices in range), and keep the `reference.json` anchors consistent with the real reference run.
