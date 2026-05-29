# Paper's Method

## Key Contribution

ParoQuant is a post-training quantization method for LLMs that applies a learned scaled pairwise rotation transform before 4-bit block-wise linear weight quantization. Its key contribution is the transform design: combine per-channel scaling with multiple independent Givens-rotation layers inside each quantization group, so outliers are reduced while the inverse transform remains cheap to apply to activations at inference time.

## Approach

For a linear layer, the paper uses the equivalence:

`Y = XW + b = (X T^-1)(T W) + b`

It quantizes `T W` rather than `W`, then applies `T^-1` to activations during inference. The transform `T` is built per input-channel group, matching the block-wise quantization group. In the main setup, each group has size 128.

The transform contains:

- channel-wise scaling factors initialized to 1;
- `K` independent rotation stages, with the paper's main setting using `K = 8`;
- up to 64 non-overlapping channel pairs per rotation stage for a 128-channel group;
- one learned angle per selected pair.

Each pair is a Givens rotation over two channels. Within a rotation stage, pairs are independent: a channel appears in at most one pair. This makes the rotations commutative within the stage and parallelizable across pairs. The paper selects pair sets by shuffling all within-group channel pairs, greedily adding still-available non-overlapping pairs to each rotation, and skipping pairs already used by earlier rotations.

Optimization is layer-wise and uses calibration activations. For each decoder layer, the original FP16 layer output is the training target, while the input to the candidate quantized layer comes from the already quantized preceding layers. The paper uses two stages:

1. optimize rotation angles and channel-wise scaling to minimize layer output error;
2. fine-tune weights plus linear quantizer scales and zero points to further reduce the same output error.

The main W4A16 setup uses block-wise 4-bit linear quantization with group size 128, 2048 calibration samples drawn evenly from WikiText2, C4, and RedPajama, 64 Pile validation samples for parameter selection, sequence length 2048, AdamW, SmoothL1 loss, and 10 epochs per optimization stage.

## Main Claims

- **Primary claim:** For 4-bit weight-only LLM quantization, the scaled pairwise rotation transform reduces quantization degradation compared with efficient linear PTQ baselines, especially for reasoning models.
- **Constraint claim:** The transform remains inference-efficient because the rotation structure is sparse, group-local, and pair-independent; reported decoding overhead is under about 10% relative to AWQ while staying much faster than FP16.
- **Secondary claim:** The same transform idea can be extended to W4A4 quantization, where preliminary results are competitive with methods designed for weight-activation quantization.
