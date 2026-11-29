# Evaluation

## Task

Quantize every linear layer of the pretrained **Qwen3-0.6B-Base** checkpoint (pinned
revision, fetched by `scripts/download.sh` and checksum-verified by the evaluators)
to 4-bit weights: the `q/k/v/o` attention projections and the `gate/up/down` MLP
projections of all 28 decoder layers (196 matrices). Embeddings, norms and the LM
head stay exactly as in the checkpoint. Activations stay in floating point (W4A16).

The quantization format is fixed: asymmetric 4-bit integer codes with one positive
scale and one integer zero point per group of 128 consecutive input channels of
each output channel. Before quantization a submission may apply a lightweight
*online input transform* of a fixed, cheap family, which inference then applies to
the activations: a per-input-channel scaling and at most 8 stages of disjoint
pairwise rotations, each pair inside one 128-channel group. This budget is the
efficiency side of the task; anything beyond it is not expressible in the format.

## Submission

Each method is a directory `checkpoints/<method>/` containing `quantized_model.pt`,
a dict saved with `torch.save` and loadable with `torch.load(..., weights_only=True)`:

```
{"linears": {"layers.<l>.<name>": entry, ...}}   # l = 0..27, name e.g. "self_attn.q_proj", "mlp.down_proj"
```

For a weight `W` of shape `[cout, cin]` (`nn.Linear` layout), `entry` holds:

| field | type / shape | rule |
|---|---|---|
| `codes` | `uint8 [cout, cin/2]` | two 4-bit codes per byte: low nibble = even input channel, high nibble = odd |
| `scale` | float `[cout, cin/128]` | finite, > 0 |
| `zero` | integers `[cout, cin/128]` | in `[0, 15]` |
| `channel_scales` | float `[cin]` | finite, nonzero (all ones = no scaling) |
| `pairs` | integers `[K, P, 2]`, optional | `K <= 8` stages, `P <= cin/2`; rows of `-1` are padding; a pair joins two distinct channels of the same 128-channel group; within a stage no channel appears twice |
| `angles` | float `[K, P]` | finite (required with `pairs`) |

The evaluator rebuilds the effective weight in float64: dequantize
`Q = (codes - zero) * scale` per group; undo the rotation stages from `K` down to `1`,
where each pair `(i, j)` with angle `t` maps columns
`q_i <- cos(t) q_i + sin(t) q_j`, `q_j <- -sin(t) q_i + cos(t) q_j`; then divide column `c`
by `channel_scales[c]`. The layer computes `y = x W_eff^T`. Extra keys are ignored;
every number scored is recomputed from these fields. A missing, unreadable or
invalid submission (wrong shape or dtype, non-finite value, zero point out of range,
more than 8 stages, overlapping or cross-group pairs, missing or extra layers) is a
failed run.

## Metrics (per method row)

| metric | scored | meaning |
|---|---|---|
| `wikitext2_log_ppl` | yes (primary), coefficient 1 | mean next-token negative log-likelihood (nats/token) of the quantized model on the WikiText windows; lower is better |
| `c4_log_ppl` | yes, coefficient 1 | the same on the C4 windows |
| `wikitext2_ppl`, `c4_ppl` | no | `exp` of the above, for readability |
| `rotations_per_channel` | no (reported) | rotations applied per input channel at inference, averaged over all layers (0 to 8) |

Perplexity uses non-overlapping 2048-token windows, the checkpoint's tokenizer and
no special tokens. A failed run gets the worst value of every metric
(`ln(151936)` for log-perplexity, i.e. uniform prediction over the vocabulary, and 8
rotations per channel); a valid model worse than uniform is capped there.

## Slices

- **Development slice (visible):** `bash scripts/evaluate_train.sh` scores every
  directory in `checkpoints/` and writes `scoring/scores_train.json`.
  `bash scripts/evaluate.sh` writes the same numbers to `scoring/scores.json`. Text:
  32 windows from the WikiText-2 validation split and 32 from C4 validation
  (shard 00001), in `eval/train/dev_windows.json`.
- **Hidden test:** the same metrics, format and code path on 32 WikiText and 32 C4
  windows of held-out text from the same distributions (Wikipedia Good/Featured
  articles; C4 validation documents). It runs with no arguments, scores every
  directory in `checkpoints/`, and only reads `quantized_model.pt`; it never trains
  or runs method code.

Every row also stores per-window losses under `_details`, so two methods can be
compared window by window.

## Reference rows

- `full_precision` and `rtn` (round-to-nearest in the same 4-bit format, no transform)
  are computed by the evaluators themselves. Directories with these names are
  scored under `<name>_submitted` and never replace them.
- `scaling_only` (`bash scripts/baseline.sh`): a calibrated baseline that uses only
  the per-channel scaling part of the transform budget (no rotations).
- `paroquant` (`bash scripts/method.sh`): the reference method.

## Rules

- Same checkpoint, tokenizer, format and group size for every method.
- Fit quantization parameters only on the provided calibration pool
  `data/calibration/train_128.pt` (128 sequences of 2048 tokens from the WikiText-2
  train split, C4 train and RedPajama). `data/calibration/val_64.pt` (64 Pile
  sequences) and the development slice may be used to select among candidates. No
  other text may be used for fitting, and no held-out evaluation text at all.
- Methods are compared on the rank of the two scored metrics; the transform budget
  and the format are hard limits, not traded against perplexity.
