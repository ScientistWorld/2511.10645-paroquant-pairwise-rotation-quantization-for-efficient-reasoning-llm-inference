# Scientist Constraints

## Model

Quantize the pinned Qwen3-0.6B-Base checkpoint that `scripts/download.sh` fetches
(the evaluators verify its checksum). Do not switch to another checkpoint, and do
not change embeddings, norms or the LM head: the evaluators take them from the
checkpoint. The contribution is the quantization procedure, not the model.

## Quantization Setting

W4A16 weight-only quantization of all 196 decoder linear layers: asymmetric 4-bit
integer codes, one positive scale and one integer zero point in `[0, 15]` per group
of 128 consecutive input channels of each output channel. The only extra state
allowed is the bounded online input transform described in `briefing/evaluation.md`
(per-channel scaling plus at most 8 stages of disjoint within-group pairwise
rotations). No higher bit width, mixed precision, smaller groups, full-precision
residuals or outlier escape hatches: the format cannot express them, and a
submission that breaks the format is scored as a failed run.

## Calibration Data

Fit quantization and transform parameters only on the provided pool
`data/calibration/train_128.pt` (128 x 2048 tokens from WikiText-2 train, C4 train
and RedPajama). Use `data/calibration/val_64.pt` (64 Pile sequences) and the
development slice (`eval/train/`) only to select among candidates. Do not fit on any
other text, do not fetch or reconstruct held-out evaluation text, and do not tune
anything on the hidden test.

## Evaluation Data

Perplexity is measured by the evaluators on fixed 2048-token windows of held-out
WikiText and C4 text with the checkpoint's tokenizer. The hidden test uses
different windows from the development slice, drawn from the same distributions.

## Efficiency Accounting

The online transform budget is enforced, not scored: at most 8 rotation stages of
disjoint pairs inside 128-channel groups, plus per-channel scaling. The transform
actually used is reported as `rotations_per_channel`. Dense or cross-group
transforms, sequential channel dependencies within a stage and extra
high-precision weights cannot be expressed. Calibration compute is not scored but
must stay within the provided data.

## Compliance Checklist

- [ ] Same pinned Qwen3-0.6B-Base checkpoint; embeddings, norms and LM head untouched
- [ ] 4-bit codes, group size 128, integer zero points, all 196 linear layers
- [ ] Online transform within the budget (<= 8 stages of disjoint within-group pairs, per-channel scaling)
- [ ] Fitting only on `data/calibration/train_128.pt`; selection only on `val_64.pt` and the development slice
- [ ] No held-out evaluation text used or reconstructed
- [ ] Submission at `checkpoints/<method>/quantized_model.pt` in the documented format
