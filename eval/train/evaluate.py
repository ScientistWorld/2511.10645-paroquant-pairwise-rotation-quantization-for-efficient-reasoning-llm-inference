from __future__ import annotations

import argparse
import json
from pathlib import Path


DEFAULT_SUITE = (
    ("outlier_linear_g64", Path("checkpoints/paroquant_seed0/metrics.json")),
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


def _load_existing_scores(path: Path, append: bool) -> dict:
    if append and path.exists():
        scores = json.loads(path.read_text())
        scores.setdefault("experiments", {})
        return scores
    return {"slice": "train", "experiments": {}}


def _validate_config(input_path: Path, payload: dict) -> dict:
    config = payload.get("config")
    if not isinstance(config, dict):
        raise ValueError(f"{input_path} does not contain a config object")

    mismatches = []
    for key, expected in REQUIRED_CONFIG.items():
        observed = config.get(key)
        if observed != expected:
            mismatches.append(f"{key}={observed!r} (expected {expected!r})")
    if mismatches:
        raise ValueError(f"{input_path} has incompatible benchmark config: {', '.join(mismatches)}")

    return config


def _score_artifact(input_path: Path) -> dict[str, dict[str, float]]:
    if not input_path.exists():
        raise FileNotFoundError(f"missing method artifact: {input_path}")

    payload = json.loads(input_path.read_text())
    _validate_config(input_path, payload)
    raw_results = payload.get("results", {})
    if not isinstance(raw_results, dict) or not raw_results:
        raise ValueError(f"{input_path} does not contain a non-empty results object")

    results: dict[str, dict[str, float]] = {}
    for method_name, method_scores in raw_results.items():
        if not isinstance(method_scores, dict):
            continue
        missing = [metric for metric in METRICS if metric not in method_scores]
        if missing:
            raise KeyError(f"{input_path}:{method_name} missing metrics: {', '.join(missing)}")
        results[str(method_name)] = {metric: float(method_scores[metric]) for metric in METRICS}

    if not results:
        raise ValueError(f"{input_path} did not contain any scorable methods")
    return results


def _write_experiment(scores: dict, experiment: str, input_path: Path) -> None:
    payload = json.loads(input_path.read_text())
    config = _validate_config(input_path, payload)
    scores["experiments"][experiment] = {
        "slice": "train",
        "source_artifact": str(input_path),
        "artifact_config": {key: config[key] for key in sorted(REQUIRED_CONFIG)},
        "results": _score_artifact(input_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, help="method metrics artifact to score")
    parser.add_argument("--output", type=Path, default=Path("scoring/scores_train.json"))
    parser.add_argument("--experiment", default="outlier_linear_g64")
    parser.add_argument("--append", action="store_true", help="merge this experiment into an existing scores file")
    args = parser.parse_args()

    scores = _load_existing_scores(args.output, args.append)
    if args.input is not None:
        _write_experiment(scores, args.experiment, args.input)
    else:
        scores = {"slice": "train", "experiments": {}}
        for experiment, input_path in DEFAULT_SUITE:
            _write_experiment(scores, experiment, input_path)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
