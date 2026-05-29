from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass
class SyntheticConfig:
    seed: int = 0
    in_features: int = 128
    out_features: int = 128
    group_size: int = 64
    train_samples: int = 512
    test_samples: int = 512


def _outlier_channels(in_features: int) -> torch.Tensor:
    base = torch.tensor([3, 17, 44, 65, 91, 118])
    return base[base < in_features]


def make_outlier_weight(
    in_features: int,
    out_features: int,
    seed: int,
    scale: float = 1.0,
) -> torch.Tensor:
    """Create a deterministic linear weight with concentrated outlier channels."""
    gen = torch.Generator().manual_seed(seed)
    weight = torch.randn(in_features, out_features, generator=gen) * 0.08 * scale
    channels = _outlier_channels(in_features)
    multipliers = torch.tensor([18.0, 13.0, 10.0, 16.0, 12.0, 15.0])[: len(channels)]
    weight[channels] *= multipliers.unsqueeze(1)
    spike_cols = math.ceil(out_features / 7)
    weight[channels, ::7] += torch.randn(len(channels), spike_cols, generator=gen) * 2.5 * scale
    return weight


def make_outlier_linear_problem(cfg: SyntheticConfig) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return weight, train inputs, train targets, and test inputs for a single layer."""
    gen = torch.Generator().manual_seed(cfg.seed)
    weight = make_outlier_weight(cfg.in_features, cfg.out_features, cfg.seed)
    train_x = torch.randn(cfg.train_samples, cfg.in_features, generator=gen)
    test_x = torch.randn(cfg.test_samples, cfg.in_features, generator=gen)
    channels = _outlier_channels(cfg.in_features)
    train_x[:, channels] *= 1.3
    test_x[:, channels] *= 1.3
    return weight, train_x, train_x @ weight, test_x


def make_outlier_layerwise_problem(cfg: SyntheticConfig) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Return a two-layer synthetic decoder stack for layer-wise compensation tests."""
    gen = torch.Generator().manual_seed(cfg.seed + 10_000)
    w1 = make_outlier_weight(cfg.in_features, cfg.out_features, cfg.seed + 101)
    w2 = make_outlier_weight(cfg.out_features, cfg.out_features, cfg.seed + 202, scale=0.75)
    train_x = torch.randn(cfg.train_samples, cfg.in_features, generator=gen)
    test_x = torch.randn(cfg.test_samples, cfg.in_features, generator=gen)
    channels = _outlier_channels(cfg.in_features)
    train_x[:, channels] *= 1.2
    test_x[:, channels] *= 1.2
    return [w1, w2], train_x, test_x
