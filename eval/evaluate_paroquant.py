from __future__ import annotations

import argparse
import json
from pathlib import Path


METRICS = (
    "relative_mse",
    "output_snr_db",
    "weight_relative_mse",
    "max_channel_abs",
    "full_rotation_param_ratio",
    "valid_pairs",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("checkpoints/paroquant_small/metrics.json"))
    parser.add_argument("--output", type=Path, default=Path("scoring/scores.json"))
    parser.add_argument("--experiment", default="outlier_linear_g64")
    parser.add_argument("--append", action="store_true", help="merge this experiment into an existing scores file")
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"missing method artifact: {args.input}")

    payload = json.loads(args.input.read_text())
    results = {}
    for method_name, method_scores in payload["results"].items():
        missing = [metric for metric in METRICS if metric not in method_scores]
        if missing:
            raise KeyError(f"{method_name} missing required metrics: {', '.join(missing)}")
        results[method_name] = {metric: float(method_scores[metric]) for metric in METRICS}

    if args.append and args.output.exists():
        scores = json.loads(args.output.read_text())
        scores.setdefault("experiments", {})
    else:
        scores = {"experiments": {}}
    scores["experiments"][args.experiment] = {"results": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
