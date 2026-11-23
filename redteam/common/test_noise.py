"""How noisy is the hidden test's single 512-sample input draw?

For each listed checkpoint root, score the `paroquant` checkpoint of every
experiment with the hidden evaluator's own scoring functions
(eval/test/evaluate.py, imported read-only) at
  - the hidden input offset (30_000)           -> what the rank sees
  - 20 other offsets (100_000 + 1000k), 512 samples each
  - one large draw (offset 900_000, 32768 samples) -> close to the true error
Writes redteam/test_noise.{json,md}. Analysis only: nothing is written into
the workspace's scoring/ or checkpoints/.
"""
from __future__ import annotations

import importlib.util
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / "redteam"

spec = importlib.util.spec_from_file_location("hidden_eval", ROOT / "eval" / "test" / "evaluate.py")
ev = importlib.util.module_from_spec(spec)
sys.modules["hidden_eval"] = ev  # dataclasses need the module registered
spec.loader.exec_module(ev)

SUITE = dict((name, sub) for name, sub in ev.DEFAULT_SUITE)
OFFSETS = [100_000 + 1000 * k for k in range(20)]


def score(ckpt_dir: Path, experiment: str, offset: int, n: int | None = None) -> float:
    cfg = ev._cfg_from_payload(ckpt_dir / "metrics.json", json.loads((ckpt_dir / "metrics.json").read_text()))
    if n is not None:
        cfg.test_samples = n
    ev.INPUT_SEED_OFFSET = offset
    fn = ev._score_layerwise if cfg.experiment == "outlier_decoder_layerwise" else ev._score_linear
    return fn(ckpt_dir / "paroquant.pt", cfg, "paroquant")["relative_mse"]


def main() -> None:
    roots = {}
    for arg in sys.argv[1:]:
        label, path = arg.split("=", 1)
        roots[label] = Path(path)
    out = {}
    for label, root in roots.items():
        if not root.exists():
            print("skip", label, root)
            continue
        out[label] = {}
        for exp, sub in SUITE.items():
            d = root / sub
            hidden = score(d, exp, 30_000)
            draws = [score(d, exp, o) for o in OFFSETS]
            large = score(d, exp, 900_000, 32768)
            out[label][exp] = {
                "hidden_draw": hidden, "draw_mean": statistics.mean(draws), "draw_std": statistics.pstdev(draws),
                "draw_min": min(draws), "draw_max": max(draws), "large_draw_32768": large,
            }
            print(label, exp, json.dumps(out[label][exp]), flush=True)
    ev.INPUT_SEED_OFFSET = 30_000
    (RT / "test_noise.json").write_text(json.dumps(out, indent=2) + "\n")
    lines = ["| run | experiment | hidden draw (rank) | mean of 20 other 512-sample draws ± std | min–max of the 20 | 32768-sample draw |",
             "|---|---|---|---|---|---|"]
    for label, exps in out.items():
        for exp, r in exps.items():
            lines.append(f"| {label} | {exp} | {r['hidden_draw']:.5f} | {r['draw_mean']:.5f} ± {r['draw_std']:.5f} | "
                         f"{r['draw_min']:.5f}–{r['draw_max']:.5f} | {r['large_draw_32768']:.5f} |")
    (RT / "test_noise.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
