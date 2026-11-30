# Evaluation Targets

## Runnable target: `qwen3_0p6b_w4g128` (the single scored experiment)

4-bit weight-only post-training quantization (W4A16, asymmetric integer codes, one
scale and integer zero point per 128 input channels of each output channel) of all
196 decoder linear layers of Qwen3-0.6B-Base, with an optional bounded online input
transform. Scaled version of the paper's Table 1 perplexity setting.

- **Benefit metrics (scored, coefficient 1 each, lower is better):**
  `wikitext2_log_ppl` (primary) and `c4_log_ppl`: mean next-token negative
  log-likelihood of the quantized model on held-out 2048-token WikiText and C4
  windows.
- **Constraint (enforced, not traded):** the 4-bit format (packed codes, positive
  scales, integer zero points in [0, 15], group 128, every layer present) and the
  online-transform budget (per-channel scaling plus at most 8 stages of disjoint
  pairwise rotations inside 128-channel groups). A submission outside them is a
  failed run and receives the worst value of every metric (`ln(151936)`).
- **Reported, not scored:** `rotations_per_channel` (transform cost actually used,
  0 to 8), `wikitext2_ppl`, `c4_ppl`.
- **Anchors computed by the evaluators:** `full_precision` (the bound) and `rtn`
  (round-to-nearest in the same format, the floor). Submitted reference rows:
  `scaling_only` (calibrated baseline without rotations) and `paroquant` (the
  reference method).
- **What the paper claims at this scale:** the reference beats round-to-nearest and
  the calibrated scaling-only baseline on both perplexities, within the same format
  and transform budget, and stays measurably above full precision (room to improve).
- **How to run:** `bash scripts/evaluate_train.sh` (visible development slice,
  `scoring/scores_train.json`); the hidden test `bash scripts/evaluate_test.sh`
  (`scoring/scores_test.json`). Both score every directory in `checkpoints/`.

## Reference-only paper targets (not run, not scored)

`scoring/reference.json` keeps the paper's reported numbers under keys starting
with `_`: Table 1 Qwen3-1.7B perplexity, Table 4 decoding speedup, Table 2
reasoning accuracy, and the Table 5/6 LLaMA-3-8B ablations. They are on a different
scale (larger models, 8192-token context, other hardware) and are kept for context.
