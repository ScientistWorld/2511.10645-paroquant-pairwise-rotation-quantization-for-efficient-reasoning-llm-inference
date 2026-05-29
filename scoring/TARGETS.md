# Evaluation Targets

## Runnable Target: outlier_linear_g64

Tests whether the implemented ParoQuant transform reduces output distortion on
an outlier-heavy linear layer under 4-bit group-wise quantization.

- **Metric:** `relative_mse` (lower is better)
- **Supporting metrics:** `output_snr_db`, `weight_relative_mse`,
  `max_channel_abs`
- **Constraint metrics:** `full_rotation_param_ratio`, `valid_pairs`
- **How to run evaluation:** `bash scripts/reproduce.sh`, then inspect
  `scoring/scores.json`.

## Runnable Target: outlier_linear_g64_seed1

Repeats the outlier-heavy linear-layer target with an independent random seed.
This gives future agents a second comparable setting and checks whether the
benefit survives a different sampled weight/input distribution.

- **Metric:** `relative_mse` (lower is better)
- **Supporting metrics:** `output_snr_db`, `weight_relative_mse`,
  `max_channel_abs`
- **Constraint metrics:** `full_rotation_param_ratio`, `valid_pairs`
- **How to run evaluation:** `bash scripts/run.sh` in the compute container,
  then inspect `scoring/scores.json`.

## Runnable Target: outlier_decoder_layerwise

Tests whether the quantization benefit survives a compact layer-wise setting
where a later layer is calibrated on outputs from an already quantized preceding
layer, matching the paper's sequential compensation protocol.

- **Metric:** `relative_mse` (lower is better)
- **Supporting metrics:** `output_snr_db`, `weight_relative_mse`,
  `max_channel_abs`
- **Constraint metrics:** `full_rotation_param_ratio`, `valid_pairs`
- **How to run evaluation:** `bash scripts/run.sh` in the compute container,
  then inspect `scoring/scores.json`.
