#!/bin/bash
# Evaluation-only job script for the train/test scoring split.

set -e

cd /home/user

python validate.py --reference-only

rm -f scoring/scores_train.json scoring/scores_test.json

bash scripts/evaluate_train.sh /home/user/checkpoints
bash scripts/evaluate_test.sh /home/user/checkpoints

python - <<'PY'
import json
from pathlib import Path

train = json.loads(Path("scoring/scores_train.json").read_text())
test = json.loads(Path("scoring/scores_test.json").read_text())
reference = json.loads(Path("scoring/reference.json").read_text())

expected_experiments = set(train.get("experiments", {})) | set(test.get("experiments", {}))
for label, payload in (("train", train), ("test", test)):
    observed_experiments = set(payload.get("experiments", {}))
    if observed_experiments != expected_experiments:
        raise SystemExit(f"{label} experiments mismatch: {sorted(observed_experiments)} != {sorted(expected_experiments)}")
    for experiment, spec in reference["experiments"].items():
        expected_metrics = set(spec["metrics"])
        results = payload["experiments"][experiment].get("results", {})
        if not results:
            raise SystemExit(f"{label}:{experiment} has no method results")
        for method_name, metrics in results.items():
            observed_metrics = set(metrics)
            if observed_metrics != expected_metrics:
                raise SystemExit(
                    f"{label}:{experiment}:{method_name} metrics mismatch: "
                    f"{sorted(observed_metrics)} != {sorted(expected_metrics)}"
                )
            nulls = [name for name, value in metrics.items() if value is None]
            if nulls:
                raise SystemExit(f"{label}:{experiment}:{method_name} has null metrics: {nulls}")

for experiment in expected_experiments:
    train_methods = set(train["experiments"][experiment]["results"])
    test_methods = set(test["experiments"][experiment]["results"])
    if train_methods != test_methods:
        raise SystemExit(f"{experiment} method mismatch: {sorted(train_methods)} != {sorted(test_methods)}")

print("train/test scoring payloads are complete")
PY
