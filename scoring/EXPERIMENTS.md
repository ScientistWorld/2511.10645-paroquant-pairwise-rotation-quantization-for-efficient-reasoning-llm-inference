# Experiment Overview

## qwen3_0p6b_w4g128

The single scored experiment. It asks how close a 4-bit weight-only quantization
of a real pretrained language model (Qwen3-0.6B-Base, all 196 linear layers,
group size 128) can stay to the full-precision model when the online inference
cost is held to a small fixed budget and every method gets the same small
calibration pool.

- **Benefit (scored):** language-modeling quality of the quantized model, as
  log-perplexity on held-out WikiText and C4 text (equal coefficients; WikiText is
  the primary metric). Lower is better; the full-precision model is the bound and
  round-to-nearest quantization is the floor any method should clear.
- **Constraint (enforced):** the 4-bit format and the online-transform budget. A
  submission outside them is a failed run and receives the worst value of every
  metric. The transform cost actually used is reported (`rotations_per_channel`)
  but not scored, so spending less of the budget never compensates for worse
  perplexity.
- **Train vs. test:** the development slice (`scores_train.json`) and the hidden
  test (`scores_test.json`) use different windows of the same two text
  distributions, so a method tuned to the development windows does not gain on the
  test.

Paper-reported full-model numbers (Qwen3-1.7B and larger, 8192-token context,
reasoning benchmarks, decoding speed) are kept in `scoring/reference.json` under
keys starting with `_` for context only; they are not on this benchmark's scale.
