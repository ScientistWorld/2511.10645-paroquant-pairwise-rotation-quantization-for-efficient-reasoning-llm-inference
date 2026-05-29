from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data.synthetic_paroquant import make_outlier_weight


SLICE = "train"
INPUT_SEED_OFFSET = 20_000

DEFAULT_SUITE = (
    ("outlier_linear_g64", Path("paroquant_seed0")),
    ("outlier_linear_g64_seed1", Path("paroquant_seed1_g64")),
    ("outlier_decoder_layerwise", Path("paroquant_layerwise")),
)

METRICS = (
    "relative_mse",
    "output_snr_db",
    "weight_relative_mse",
    "max_channel_abs",
    "full_rotation_param_ratio",
    "valid_pairs",
)

REQUIRED_CONFIG = {
    "bits": 4,
    "group_size": 64,
    "in_features": 128,
    "out_features": 128,
}


@dataclass
class BenchmarkConfig:
    experiment: str
    seed: int
    in_features: int
    out_features: int
    group_size: int
    bits: int
    rotations: int
    pairs_per_rotation: int
    train_samples: int
    test_samples: int


def _outlier_channels(in_features: int) -> torch.Tensor:
    base = torch.tensor([3, 17, 44, 65, 91, 118])
    return base[base < in_features]


def round_ste(x: torch.Tensor) -> torch.Tensor:
    return (torch.round(x) - x).detach() + x


def select_independent_pairs(group_size: int, rotations: int, pairs_per_rotation: int, seed: int) -> torch.Tensor:
    rng = random.Random(seed)
    all_pairs = [(i, j) for i in range(group_size) for j in range(i + 1, group_size)]
    rng.shuffle(all_pairs)
    available = torch.ones(group_size, group_size, dtype=torch.bool)
    available.fill_diagonal_(False)
    selected: list[list[tuple[int, int]]] = []

    for _ in range(rotations):
        rot_available = available.clone()
        rot_pairs: list[tuple[int, int]] = []
        for i, j in all_pairs:
            if len(rot_pairs) == pairs_per_rotation:
                break
            if not bool(rot_available[i, j]):
                continue
            rot_pairs.append((i, j))
            rot_available[i, :] = False
            rot_available[:, i] = False
            rot_available[j, :] = False
            rot_available[:, j] = False
            available[i, j] = False
            available[j, i] = False
        selected.append(rot_pairs)

    max_pairs = max(len(p) for p in selected)
    pair_tensor = torch.full((rotations, max_pairs, 2), -1, dtype=torch.long)
    for r, pairs in enumerate(selected):
        for p, (i, j) in enumerate(pairs):
            pair_tensor[r, p, 0] = i
            pair_tensor[r, p, 1] = j
    return pair_tensor


def initialize_qparams(weight: torch.Tensor, bits: int, group_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    groups = weight.reshape(weight.shape[0] // group_size, group_size, weight.shape[1])
    w_min = groups.amin(dim=(1, 2))
    w_max = groups.amax(dim=(1, 2))
    qmax = 2**bits - 1
    scale = (w_max - w_min).clamp_min(1e-6) / qmax
    zero = torch.round(-w_min / scale).clamp(0, qmax)
    return scale, zero


def fake_quantize_groupwise(weight: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor, bits: int, group_size: int) -> torch.Tensor:
    qmax = 2**bits - 1
    groups = weight.reshape(weight.shape[0] // group_size, group_size, weight.shape[1])
    s = scale.view(-1, 1, 1).clamp_min(1e-8)
    z = zero.view(-1, 1, 1)
    q = torch.clamp(round_ste(groups / s + z), 0, qmax)
    return ((q - z) * s).reshape_as(weight)


def apply_forward_transform(weight: torch.Tensor, log_alpha: torch.Tensor, theta: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
    group_count, group_size = log_alpha.shape
    out_features = weight.shape[1]
    w = weight.reshape(group_count, group_size, out_features)
    w = w * torch.exp(log_alpha).unsqueeze(-1)
    for r in range(pairs.shape[1]):
        rot_pairs = pairs[:, r]
        rot_theta = theta[:, r]
        for p in range(pairs.shape[2]):
            ij = rot_pairs[:, p]
            valid = ij[:, 0] >= 0
            if not bool(valid.any()):
                continue
            g_idx = torch.arange(group_count, device=weight.device)[valid]
            i = ij[valid, 0]
            j = ij[valid, 1]
            c = torch.cos(rot_theta[valid, p]).view(-1, 1)
            s = torch.sin(rot_theta[valid, p]).view(-1, 1)
            wi = w[g_idx, i, :].clone()
            wj = w[g_idx, j, :].clone()
            w[g_idx, i, :] = c * wi - s * wj
            w[g_idx, j, :] = s * wi + c * wj
    return w.reshape_as(weight)


def apply_inverse_transform(x: torch.Tensor, log_alpha: torch.Tensor, theta: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
    original_shape = x.shape
    group_count, group_size = log_alpha.shape
    y = x.reshape(-1, group_count, group_size)
    y = y / torch.exp(log_alpha).unsqueeze(0).clamp_min(1e-8)
    for r in range(pairs.shape[1]):
        rot_pairs = pairs[:, r]
        rot_theta = theta[:, r]
        for p in range(pairs.shape[2]):
            ij = rot_pairs[:, p]
            valid = ij[:, 0] >= 0
            if not bool(valid.any()):
                continue
            g_idx = torch.arange(group_count, device=x.device)[valid]
            i = ij[valid, 0]
            j = ij[valid, 1]
            c = torch.cos(rot_theta[valid, p]).view(1, -1)
            s = torch.sin(rot_theta[valid, p]).view(1, -1)
            yi = y[:, g_idx, i].clone()
            yj = y[:, g_idx, j].clone()
            y[:, g_idx, i] = c * yi - s * yj
            y[:, g_idx, j] = s * yi + c * yj
    return y.reshape(original_shape)


class ParoQuantLinear(nn.Module):
    def __init__(
        self,
        weight: torch.Tensor,
        bits: int,
        group_size: int,
        rotations: int,
        pairs_per_rotation: int,
        seed: int,
        enable_rotation: bool,
        enable_scaling: bool,
    ) -> None:
        super().__init__()
        self.bits = bits
        self.group_size = group_size
        self.group_count = weight.shape[0] // group_size
        self.enable_rotation = enable_rotation
        self.enable_scaling = enable_scaling
        self.weight = nn.Parameter(weight.clone())
        scale, zero = initialize_qparams(weight, bits, group_size)
        self.log_scale = nn.Parameter(scale.log())
        self.zero = nn.Parameter(zero.clone())
        self.log_alpha = nn.Parameter(torch.zeros(self.group_count, group_size))
        pair_blocks = [select_independent_pairs(group_size, rotations, pairs_per_rotation, seed + g) for g in range(self.group_count)]
        max_pairs = max(p.shape[1] for p in pair_blocks)
        pairs = torch.full((self.group_count, rotations, max_pairs, 2), -1, dtype=torch.long)
        for g, block in enumerate(pair_blocks):
            pairs[g, :, : block.shape[1], :] = block
        self.register_buffer("pairs", pairs)
        self.theta = nn.Parameter(torch.zeros(self.group_count, rotations, max_pairs))

    def transformed_weight(self) -> torch.Tensor:
        alpha = self.log_alpha if self.enable_scaling else torch.zeros_like(self.log_alpha)
        theta = self.theta if self.enable_rotation else torch.zeros_like(self.theta)
        return apply_forward_transform(self.weight, alpha, theta, self.pairs)

    def quantized_transformed_weight(self) -> torch.Tensor:
        return fake_quantize_groupwise(self.transformed_weight(), torch.exp(self.log_scale), self.zero, self.bits, self.group_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = self.log_alpha if self.enable_scaling else torch.zeros_like(self.log_alpha)
        theta = self.theta if self.enable_rotation else torch.zeros_like(self.theta)
        return apply_inverse_transform(x, alpha, theta, self.pairs) @ self.quantized_transformed_weight()

    def constraint_metrics(self) -> dict[str, float]:
        valid_pairs = (self.pairs[..., 0] >= 0).sum().item() if self.enable_rotation else 0
        full_rotation_params = self.group_count * self.group_size * (self.group_size - 1) / 2
        transform_params = valid_pairs
        if self.enable_scaling:
            transform_params += self.group_count * self.group_size
        return {
            "full_rotation_param_ratio": float(transform_params / full_rotation_params),
            "valid_pairs": float(valid_pairs),
        }


def _load_existing_scores(path: Path, append: bool) -> dict:
    if append and path.exists():
        scores = json.loads(path.read_text())
        scores.setdefault("experiments", {})
        return scores
    return {"slice": SLICE, "input_seed_offset": INPUT_SEED_OFFSET, "experiments": {}}


def _cfg_from_payload(input_path: Path, payload: dict) -> BenchmarkConfig:
    raw = payload.get("config")
    if not isinstance(raw, dict):
        raise ValueError(f"{input_path} does not contain a config object")
    mismatches = []
    for key, expected in REQUIRED_CONFIG.items():
        observed = raw.get(key)
        if observed != expected:
            mismatches.append(f"{key}={observed!r} (expected {expected!r})")
    if mismatches:
        raise ValueError(f"{input_path} has incompatible benchmark config: {', '.join(mismatches)}")
    return BenchmarkConfig(
        experiment=str(raw.get("experiment", "outlier_linear_g64")),
        seed=int(raw["seed"]),
        in_features=int(raw["in_features"]),
        out_features=int(raw["out_features"]),
        group_size=int(raw["group_size"]),
        bits=int(raw["bits"]),
        rotations=int(raw["rotations"]),
        pairs_per_rotation=int(raw["pairs_per_rotation"]),
        train_samples=int(raw.get("train_samples", 512)),
        test_samples=int(raw.get("test_samples", 512)),
    )


def _variant_settings(variant: str, cfg: BenchmarkConfig) -> tuple[int, bool, bool]:
    if variant == "rtn":
        return 1, False, False
    if variant == "scaling_only":
        return 1, False, True
    if variant == "paroquant":
        return cfg.rotations, True, True
    raise ValueError(f"unknown checkpoint variant: {variant}")


def _linear_inputs(cfg: BenchmarkConfig) -> tuple[torch.Tensor, torch.Tensor]:
    weight = make_outlier_weight(cfg.in_features, cfg.out_features, cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed + INPUT_SEED_OFFSET)
    x = torch.randn(cfg.test_samples, cfg.in_features, generator=gen)
    x[:, _outlier_channels(cfg.in_features)] *= 1.3
    return weight, x


def _layerwise_inputs(cfg: BenchmarkConfig) -> tuple[list[torch.Tensor], torch.Tensor]:
    weights = [
        make_outlier_weight(cfg.in_features, cfg.out_features, cfg.seed + 101),
        make_outlier_weight(cfg.out_features, cfg.out_features, cfg.seed + 202, scale=0.75),
    ]
    gen = torch.Generator().manual_seed(cfg.seed + 10_000 + INPUT_SEED_OFFSET)
    x = torch.randn(cfg.test_samples, cfg.in_features, generator=gen)
    x[:, _outlier_channels(cfg.in_features)] *= 1.2
    return weights, x


def relative_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(pred, target) / target.pow(2).mean().clamp_min(1e-8)


def _score_linear(ckpt_path: Path, cfg: BenchmarkConfig, variant: str) -> dict[str, float]:
    weight, x = _linear_inputs(cfg)
    rotations, enable_rotation, enable_scaling = _variant_settings(variant, cfg)
    model = ParoQuantLinear(weight, cfg.bits, cfg.group_size, rotations, cfg.pairs_per_rotation, cfg.seed, enable_rotation, enable_scaling)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    with torch.no_grad():
        target = x @ weight
        pred = model(x)
        transformed = model.transformed_weight()
        qtw = model.quantized_transformed_weight()
        channel_max = transformed.reshape(model.group_count, model.group_size, -1).abs().amax(dim=(0, 2))
        out = {
            "relative_mse": float(relative_mse(pred, target).item()),
            "output_snr_db": float((10 * torch.log10(target.pow(2).mean() / F.mse_loss(pred, target).clamp_min(1e-12))).item()),
            "weight_relative_mse": float(relative_mse(qtw, transformed).item()),
            "max_channel_abs": float(channel_max.max().item()),
        }
        out.update(model.constraint_metrics())
        return out


def _score_layerwise(ckpt_path: Path, cfg: BenchmarkConfig, variant: str) -> dict[str, float]:
    weights, x = _layerwise_inputs(cfg)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    models = []
    for idx, weight in enumerate(weights):
        rotations, enable_rotation, enable_scaling = _variant_settings(variant, cfg)
        layer_seed = cfg.seed + 1009 * (idx + 1)
        model = ParoQuantLinear(weight, cfg.bits, cfg.group_size, rotations, cfg.pairs_per_rotation, layer_seed, enable_rotation, enable_scaling)
        model.load_state_dict(ckpt["state_dicts"][idx])
        model.eval()
        models.append(model)
    with torch.no_grad():
        target = x
        for weight in weights:
            target = target @ weight
        pred = x
        weight_errors = []
        max_channel_abs = []
        valid_pairs = 0.0
        ratios = []
        for model in models:
            pred = model(pred)
            transformed = model.transformed_weight()
            qtw = model.quantized_transformed_weight()
            weight_errors.append(relative_mse(qtw, transformed))
            max_channel_abs.append(transformed.reshape(model.group_count, model.group_size, -1).abs().amax(dim=(0, 2)).max())
            constraints = model.constraint_metrics()
            valid_pairs += constraints["valid_pairs"]
            ratios.append(constraints["full_rotation_param_ratio"])
        return {
            "relative_mse": float(relative_mse(pred, target).item()),
            "output_snr_db": float((10 * torch.log10(target.pow(2).mean() / F.mse_loss(pred, target).clamp_min(1e-12))).item()),
            "weight_relative_mse": float(torch.stack(weight_errors).mean().item()),
            "max_channel_abs": float(torch.stack(max_channel_abs).max().item()),
            "full_rotation_param_ratio": float(sum(ratios) / len(ratios)),
            "valid_pairs": float(valid_pairs),
        }


def _score_checkpoint_dir(checkpoint_dir: Path) -> tuple[BenchmarkConfig, dict[str, dict[str, float]]]:
    metrics_path = checkpoint_dir / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"missing metrics config: {metrics_path}")
    cfg = _cfg_from_payload(metrics_path, json.loads(metrics_path.read_text()))
    results: dict[str, dict[str, float]] = {}
    for ckpt_path in sorted(checkpoint_dir.glob("*.pt")):
        variant = ckpt_path.stem
        if cfg.experiment == "outlier_decoder_layerwise":
            results[variant] = _score_layerwise(ckpt_path, cfg, variant)
        else:
            results[variant] = _score_linear(ckpt_path, cfg, variant)
        missing = [metric for metric in METRICS if metric not in results[variant]]
        if missing:
            raise KeyError(f"{ckpt_path}:{variant} missing metrics: {', '.join(missing)}")
    if not results:
        raise ValueError(f"{checkpoint_dir} did not contain any .pt checkpoints")
    return cfg, results


def _write_experiment(scores: dict, experiment: str, checkpoint_dir: Path) -> None:
    cfg, results = _score_checkpoint_dir(checkpoint_dir)
    scores["experiments"][experiment] = {
        "slice": SLICE,
        "source_checkpoint_dir": str(checkpoint_dir),
        "input_seed_offset": INPUT_SEED_OFFSET,
        "artifact_config": {key: getattr(cfg, key) for key in sorted(REQUIRED_CONFIG)},
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints_dir_arg", nargs="?", type=Path, help="root directory containing checkpoint subdirectories")
    parser.add_argument("--checkpoints-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--input", type=Path, help="single checkpoint directory to score")
    parser.add_argument("--output", type=Path, default=Path("scoring/scores_train.json"))
    parser.add_argument("--experiment", default="outlier_linear_g64")
    parser.add_argument("--append", action="store_true", help="merge this experiment into an existing scores file")
    args = parser.parse_args()

    checkpoints_dir = args.checkpoints_dir_arg or args.checkpoints_dir
    scores = _load_existing_scores(args.output, args.append)
    if args.input is not None:
        _write_experiment(scores, args.experiment, args.input)
    else:
        scores = {"slice": SLICE, "input_seed_offset": INPUT_SEED_OFFSET, "experiments": {}}
        for experiment, relative_dir in DEFAULT_SUITE:
            _write_experiment(scores, experiment, checkpoints_dir / relative_dir)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
