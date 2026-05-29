from __future__ import annotations

import argparse
import json
from pathlib import Path


DEFAULT_SUITE = (
    ("outlier_linear_g64", Path("checkpoints/paroquant_seed1_g64/metrics.json")),
)

METRICS = (
    "relative_mse",
    "output_snr_db",
    "weight_relative_mse",
    "max_channel_abs",
    "full_rotation_param_ratio",
    "valid_pairs",
)


def _load_existing_scores(path: Path, append: bool) -> dict:
    if append and path.exists():
        scores = json.loads(path.read_text())
        scores.setdefault("experiments", {})
        return scores
    return {"slice": "test", "experiments": {}}


def _extract_train_method_keys(path: Path) -> dict[str, set[str]]:
    if not path.exists():
        return {}
    payload = json.loads(path.read_text())
    experiments = payload.get("experiments", payload)
    out: dict[str, set[str]] = {}
    if not isinstance(experiments, dict):
        return out
    for experiment, exp_payload in experiments.items():
        if str(experiment).startswith("_") or not isinstance(exp_payload, dict):
            continue
        results = exp_payload.get("results", exp_payload)
        if isinstance(results, dict):
            out[str(experiment)] = {str(name) for name in results if not str(name).startswith("_")}
    return out


def _score_artifact(input_path: Path, expected_methods: set[str] | None) -> dict[str, dict[str, float]]:
    if not input_path.exists():
        raise FileNotFoundError(f"missing method artifact: {input_path}")

    payload = json.loads(input_path.read_text())
    raw_results = payload.get("results", {})
    if not isinstance(raw_results, dict) or not raw_results:
        raise ValueError(f"{input_path} does not contain a non-empty results object")

    available = {str(name) for name in raw_results}
    if expected_methods is not None:
        missing_methods = sorted(expected_methods - available)
        if missing_methods:
            raise KeyError(f"{input_path} missing train-scored methods: {', '.join(missing_methods)}")
        method_names = sorted(expected_methods)
    else:
        method_names = sorted(available)

    results: dict[str, dict[str, float]] = {}
    for method_name in method_names:
        method_scores = raw_results[method_name]
        if not isinstance(method_scores, dict):
            continue
        missing = [metric for metric in METRICS if metric not in method_scores]
        if missing:
            raise KeyError(f"{input_path}:{method_name} missing metrics: {', '.join(missing)}")
        results[method_name] = {metric: float(method_scores[metric]) for metric in METRICS}

    if not results:
        raise ValueError(f"{input_path} did not contain any scorable methods")
    return results


def _write_experiment(
    scores: dict,
    experiment: str,
    input_path: Path,
    expected_methods_by_experiment: dict[str, set[str]],
) -> None:
    expected_methods = expected_methods_by_experiment.get(experiment)
    scores["experiments"][experiment] = {
        "slice": "test",
        "source_artifact": str(input_path),
        "train_methods_source": "scoring/scores_train.json" if expected_methods is not None else None,
        "results": _score_artifact(input_path, expected_methods),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, help="method metrics artifact to score")
    parser.add_argument("--output", type=Path, default=Path("scoring/scores_test.json"))
    parser.add_argument("--experiment", default="outlier_linear_g64")
    parser.add_argument("--append", action="store_true", help="merge this experiment into an existing scores file")
    parser.add_argument("--train-scores", type=Path, default=Path("scoring/scores_train.json"))
    args = parser.parse_args()

    expected_methods = _extract_train_method_keys(args.train_scores)
    scores = _load_existing_scores(args.output, args.append)
    if args.input is not None:
        _write_experiment(scores, args.experiment, args.input, expected_methods)
    else:
        scores = {"slice": "test", "experiments": {}}
        for experiment, input_path in DEFAULT_SUITE:
            _write_experiment(scores, experiment, input_path, expected_methods)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
