from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.synthetic_paroquant import (
    SyntheticConfig,
    make_outlier_layerwise_problem,
    make_outlier_linear_problem,
)


def round_ste(x: torch.Tensor) -> torch.Tensor:
    return (torch.round(x) - x).detach() + x


def select_independent_pairs(group_size: int, rotations: int, pairs_per_rotation: int, seed: int) -> torch.Tensor:
    """Algorithm A1 from ParoQuant, using zero-based channel indices."""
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


def fake_quantize_groupwise(
    weight: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor,
    bits: int,
    group_size: int,
) -> torch.Tensor:
    qmax = 2**bits - 1
    groups = weight.reshape(weight.shape[0] // group_size, group_size, weight.shape[1])
    s = scale.view(-1, 1, 1).clamp_min(1e-8)
    z = zero.view(-1, 1, 1)
    q = torch.clamp(round_ste(groups / s + z), 0, qmax)
    return ((q - z) * s).reshape_as(weight)


def apply_forward_transform(weight: torch.Tensor, log_alpha: torch.Tensor, theta: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
    """Apply T(W): channel-wise scaling followed by sequential independent rotations."""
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
    """Apply row-vector activations X T^{-1}, matching Equation 5 plus inverse scaling."""
    original_shape = x.shape
    group_count, group_size = log_alpha.shape
    y = x.reshape(-1, group_count, group_size)
    y = y / torch.exp(log_alpha).unsqueeze(0).clamp_min(1e-8)
    for r in range(pairs.shape[1]):
        rot_pairs = pairs[:, r]
        # The column update below is right-multiplication by G(-theta).
        # Using -theta here would apply the forward rotation again.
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
        enable_rotation: bool = True,
        enable_scaling: bool = True,
    ) -> None:
        super().__init__()
        if weight.shape[0] % group_size != 0:
            raise ValueError("input dimension must be divisible by group_size")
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
        for g, p in enumerate(pair_blocks):
            pairs[g, :, : p.shape[1], :] = p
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
        x_t = apply_inverse_transform(x, alpha, theta, self.pairs)
        return x_t @ self.quantized_transformed_weight()

    def constraint_metrics(self) -> dict[str, float]:
        valid_pairs = (self.pairs[..., 0] >= 0).sum().item() if self.enable_rotation else 0
        full_rotation_params = self.group_count * self.group_size * (self.group_size - 1) / 2
        transform_params = valid_pairs
        if self.enable_scaling:
            transform_params += self.group_count * self.group_size
        return {
            "transform_params": float(transform_params),
            "full_rotation_param_ratio": float(transform_params / full_rotation_params),
            "valid_pairs": float(valid_pairs),
            "max_pairs_per_rotation": float((self.pairs[..., 0] >= 0).sum(dim=2).max().item()) if self.enable_rotation else 0.0,
        }


@dataclass
class ExperimentConfig:
    experiment: str = "outlier_linear_g64"
    seed: int = 0
    in_features: int = 128
    out_features: int = 128
    group_size: int = 64
    bits: int = 4
    rotations: int = 8
    pairs_per_rotation: int = 32
    train_samples: int = 512
    test_samples: int = 512
    stage1_steps: int = 240
    stage2_steps: int = 160
    lr_transform: float = 5e-2
    lr_weight: float = 1e-5
    lr_qparams: float = 1e-6
    batch_size: int = 128


def relative_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(pred, target) / target.pow(2).mean().clamp_min(1e-8)


def train_variant(name: str, cfg: ExperimentConfig, weight: torch.Tensor, train_x: torch.Tensor, train_y: torch.Tensor) -> ParoQuantLinear:
    if name == "rtn":
        model = ParoQuantLinear(weight, cfg.bits, cfg.group_size, 1, cfg.pairs_per_rotation, cfg.seed, False, False)
        for p in model.parameters():
            p.requires_grad_(False)
        return model
    if name == "scaling_only":
        model = ParoQuantLinear(weight, cfg.bits, cfg.group_size, 1, cfg.pairs_per_rotation, cfg.seed, False, True)
        optimizer = torch.optim.AdamW([model.log_alpha], lr=cfg.lr_transform, weight_decay=0.01, betas=(0.9, 0.95), eps=1e-10)
        steps = cfg.stage1_steps
    elif name == "paroquant":
        model = ParoQuantLinear(
            weight, cfg.bits, cfg.group_size, cfg.rotations, cfg.pairs_per_rotation, cfg.seed, True, True
        )
        optimizer = torch.optim.AdamW([model.log_alpha, model.theta], lr=cfg.lr_transform, weight_decay=0.01, betas=(0.9, 0.95), eps=1e-10)
        steps = cfg.stage1_steps
    else:
        raise ValueError(f"unknown variant {name}")

    for step in range(steps):
        idx = torch.randperm(train_x.shape[0])[: cfg.batch_size]
        loss = F.smooth_l1_loss(model(train_x[idx]), train_y[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    if name == "paroquant":
        optimizer2 = torch.optim.AdamW(
            [
                {"params": [model.weight], "lr": cfg.lr_weight},
                {"params": [model.log_scale, model.zero], "lr": cfg.lr_qparams},
            ],
            weight_decay=0.01,
            betas=(0.9, 0.95),
            eps=1e-10,
        )
        model.log_alpha.requires_grad_(False)
        model.theta.requires_grad_(False)
        for step in range(cfg.stage2_steps):
            idx = torch.randperm(train_x.shape[0])[: cfg.batch_size]
            loss = F.smooth_l1_loss(model(train_x[idx]), train_y[idx])
            optimizer2.zero_grad()
            loss.backward()
            optimizer2.step()
    return model


def evaluate_model(model: ParoQuantLinear, x: torch.Tensor, weight: torch.Tensor) -> dict[str, float]:
    with torch.no_grad():
        y = x @ weight
        pred = model(x)
        transformed = model.transformed_weight()
        qtw = model.quantized_transformed_weight()
        channel_max = transformed.reshape(model.group_count, model.group_size, -1).abs().amax(dim=(0, 2))
        metrics = {
            "relative_mse": float(relative_mse(pred, y).item()),
            "output_snr_db": float((10 * torch.log10(y.pow(2).mean() / F.mse_loss(pred, y).clamp_min(1e-12))).item()),
            "weight_relative_mse": float(relative_mse(qtw, transformed).item()),
            "max_channel_abs": float(channel_max.max().item()),
        }
        metrics.update(model.constraint_metrics())
        return metrics


def _synthetic_cfg(cfg: ExperimentConfig) -> SyntheticConfig:
    return SyntheticConfig(
        seed=cfg.seed,
        in_features=cfg.in_features,
        out_features=cfg.out_features,
        group_size=cfg.group_size,
        train_samples=cfg.train_samples,
        test_samples=cfg.test_samples,
    )


def train_layerwise_variant(
    name: str,
    cfg: ExperimentConfig,
    weights: list[torch.Tensor],
    train_x: torch.Tensor,
) -> list[ParoQuantLinear]:
    """Algorithm A2 on a compact stack: each layer sees quantized previous outputs."""
    models: list[ParoQuantLinear] = []
    original_x = train_x
    quantized_x = train_x
    for layer_idx, weight in enumerate(weights):
        original_y = original_x @ weight
        layer_cfg = ExperimentConfig(**{**asdict(cfg), "seed": cfg.seed + 1009 * (layer_idx + 1)})
        model = train_variant(name, layer_cfg, weight, quantized_x, original_y)
        models.append(model)
        with torch.no_grad():
            quantized_x = model(quantized_x)
            original_x = original_y
    return models


def evaluate_layerwise(models: list[ParoQuantLinear], x: torch.Tensor, weights: list[torch.Tensor]) -> dict[str, float]:
    with torch.no_grad():
        target = x
        for weight in weights:
            target = target @ weight
        pred = x
        weight_errors = []
        max_channel_abs = []
        valid_pairs = 0.0
        full_rotation_param_ratio = []
        for model in models:
            pred = model(pred)
            transformed = model.transformed_weight()
            qtw = model.quantized_transformed_weight()
            weight_errors.append(relative_mse(qtw, transformed))
            channel_max = transformed.reshape(model.group_count, model.group_size, -1).abs().amax(dim=(0, 2))
            max_channel_abs.append(channel_max.max())
            constraints = model.constraint_metrics()
            valid_pairs += constraints["valid_pairs"]
            full_rotation_param_ratio.append(constraints["full_rotation_param_ratio"])
        return {
            "relative_mse": float(relative_mse(pred, target).item()),
            "output_snr_db": float((10 * torch.log10(target.pow(2).mean() / F.mse_loss(pred, target).clamp_min(1e-12))).item()),
            "weight_relative_mse": float(torch.stack(weight_errors).mean().item()),
            "max_channel_abs": float(torch.stack(max_channel_abs).max().item()),
            "full_rotation_param_ratio": float(sum(full_rotation_param_ratio) / len(full_rotation_param_ratio)),
            "valid_pairs": float(valid_pairs),
        }


def run_linear(cfg: ExperimentConfig, output_dir: Path) -> dict[str, dict[str, float]]:
    weight, train_x, train_y, test_x = make_outlier_linear_problem(_synthetic_cfg(cfg))
    results = {}
    for variant in ["rtn", "scaling_only", "paroquant"]:
        model = train_variant(variant, cfg, weight, train_x, train_y)
        results[variant] = evaluate_model(model, test_x, weight)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "config": asdict(cfg),
                "variant": variant,
                "metrics": results[variant],
            },
            output_dir / f"{variant}.pt",
        )
    return results


def run_layerwise(cfg: ExperimentConfig, output_dir: Path) -> dict[str, dict[str, float]]:
    weights, train_x, test_x = make_outlier_layerwise_problem(_synthetic_cfg(cfg))
    results = {}
    for variant in ["rtn", "scaling_only", "paroquant"]:
        models = train_layerwise_variant(variant, cfg, weights, train_x)
        results[variant] = evaluate_layerwise(models, test_x, weights)
        torch.save(
            {
                "state_dicts": [model.state_dict() for model in models],
                "config": asdict(cfg),
                "variant": variant,
                "metrics": results[variant],
            },
            output_dir / f"{variant}.pt",
        )
    return results


def run(cfg: ExperimentConfig, output_dir: Path) -> None:
    torch.manual_seed(cfg.seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    if cfg.experiment == "outlier_decoder_layerwise":
        results = run_layerwise(cfg, output_dir)
    else:
        results = run_linear(cfg, output_dir)
    payload = {
        "config": asdict(cfg),
        "results": results,
    }
    (output_dir / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/paroquant_small"))
    parser.add_argument("--stage1-steps", type=int, default=240)
    parser.add_argument("--stage2-steps", type=int, default=160)
    parser.add_argument("--train-samples", type=int, default=512)
    parser.add_argument("--test-samples", type=int, default=512)
    parser.add_argument("--rotations", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--pairs-per-rotation", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--experiment", default="outlier_linear_g64")
    args = parser.parse_args()
    cfg = ExperimentConfig(
        seed=args.seed,
        stage1_steps=args.stage1_steps,
        stage2_steps=args.stage2_steps,
        train_samples=args.train_samples,
        test_samples=args.test_samples,
        rotations=args.rotations,
        group_size=args.group_size,
        pairs_per_rotation=args.pairs_per_rotation,
        experiment=args.experiment,
    )
    run(cfg, args.output_dir)


if __name__ == "__main__":
    main()
