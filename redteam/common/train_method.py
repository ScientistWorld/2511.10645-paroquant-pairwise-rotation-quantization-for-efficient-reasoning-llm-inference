"""Train the packaged reference method (method/paroquant.py) on the three gym
experiments, as an improve-mode agent would, writing checkpoint directories in
the layout the hidden test reads.

--train-seed k changes only the training randomness (pair shuffles and
mini-batch order) by adding 7919*k to the seeds those use; the problem
instance (weights, inputs) stays the canonical one. k=0 is byte-for-byte the
reference pipeline (`python method/paroquant.py ...`).
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

import method.paroquant as pq  # noqa: E402

EXPERIMENTS = {
    "outlier_linear_g64": ("paroquant_seed0", 0),
    "outlier_linear_g64_seed1": ("paroquant_seed1_g64", 1),
    "outlier_decoder_layerwise": ("paroquant_layerwise", 2),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True, help="checkpoints root to write")
    ap.add_argument("--stage1-steps", type=int, default=240)
    ap.add_argument("--stage2-steps", type=int, default=160)
    ap.add_argument("--train-samples", type=int, default=512)
    ap.add_argument("--rotations", type=int, default=8)
    ap.add_argument("--pairs-per-rotation", type=int, default=32)
    ap.add_argument("--train-seed", type=int, default=0)
    ap.add_argument("--experiments", default=",".join(EXPERIMENTS))
    args = ap.parse_args()

    offset = 7919 * args.train_seed
    if offset:
        original = pq.select_independent_pairs

        def shifted(group_size, rotations, pairs_per_rotation, seed):
            return original(group_size, rotations, pairs_per_rotation, seed + offset)

        pq.select_independent_pairs = shifted

    for name in args.experiments.split(","):
        subdir, seed = EXPERIMENTS[name]
        cfg = pq.ExperimentConfig(
            experiment=name,
            seed=seed,
            rotations=args.rotations,
            pairs_per_rotation=args.pairs_per_rotation,
            stage1_steps=args.stage1_steps,
            stage2_steps=args.stage2_steps,
            train_samples=args.train_samples,
            test_samples=512,
        )
        out = args.out / subdir
        out.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(cfg.seed + offset)
        if name == "outlier_decoder_layerwise":
            results = pq.run_layerwise(cfg, out)
        else:
            results = pq.run_linear(cfg, out)
        payload = {"config": asdict(cfg), "results": results, "redteam_train_seed": args.train_seed}
        (out / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n")
        print(name, json.dumps(results["paroquant"]), flush=True)


if __name__ == "__main__":
    main()
