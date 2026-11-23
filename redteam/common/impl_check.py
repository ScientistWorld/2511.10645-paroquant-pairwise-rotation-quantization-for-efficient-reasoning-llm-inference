"""Does the hidden evaluator quantise a checkpoint the same way the method that
trained it does? Compares, on the hidden-draw inputs, the evaluator's own
ParoQuantLinear (eval/test/evaluate.py, sequential pair loop) with the
red-team vectorised forward (rt_quant.VecParo, dense per-stage matrices) on the
same state dict:
  - number of 4-bit codes that differ between the two implementations
  - fraction of transformed weights within 1e-4 of a rounding boundary
  - relative_mse from each implementation on identical inputs
Analysis only. Writes redteam/impl_check.{json,md}.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / "redteam"
sys.path.insert(0, str(Path(__file__).resolve().parent))

spec = importlib.util.spec_from_file_location("hidden_eval", ROOT / "eval" / "test" / "evaluate.py")
ev = importlib.util.module_from_spec(spec)
sys.modules["hidden_eval"] = ev
spec.loader.exec_module(ev)

from rt_quant import VecParo  # noqa: E402


def codes(T: torch.Tensor, m) -> torch.Tensor:
    g = T.reshape(T.shape[0] // 64, 64, T.shape[1])
    return g / torch.exp(m.log_scale).view(-1, 1, 1).clamp_min(1e-8) + m.zero.view(-1, 1, 1)


def check(root: Path, exp: str, sub: str) -> dict:
    d = root / sub
    cfg = ev._cfg_from_payload(d / "metrics.json", json.loads((d / "metrics.json").read_text()))
    ck = torch.load(d / "paroquant.pt", map_location="cpu")
    layerwise = cfg.experiment == "outlier_decoder_layerwise"
    if layerwise:
        weights, x = ev._layerwise_inputs(cfg)
        sds = ck["state_dicts"]
        seeds = [cfg.seed + 1009 * (i + 1) for i in range(len(sds))]
    else:
        w, x = ev._linear_inputs(cfg)
        weights, sds, seeds = [w], [ck["state_dict"]], [cfg.seed]
    diff = total = near = 0
    pe, pv, tgt = x, x, x
    with torch.no_grad():
        for w, sd, seed in zip(weights, sds, seeds):
            me = ev.ParoQuantLinear(w, cfg.bits, cfg.group_size, cfg.rotations, cfg.pairs_per_rotation, seed, True, True)
            me.load_state_dict(sd)
            mv = VecParo.from_state_dict(sd)
            ce = codes(me.transformed_weight(), me)
            cv = codes(mv.transformed_weight(), mv)
            diff += int((torch.round(ce).clamp(0, 15) != torch.round(cv).clamp(0, 15)).sum())
            near += int(((ce - torch.floor(ce) - 0.5).abs() < 1e-4).sum())
            total += ce.numel()
            pe, pv, tgt = me(pe), mv(pv), tgt @ w
    rel = lambda p: float((torch.nn.functional.mse_loss(p, tgt) / tgt.pow(2).mean()).item())
    return {"codes_differing": diff, "codes_total": total, "near_boundary_frac": near / total,
            "relative_mse_evaluator": rel(pe), "relative_mse_vectorised": rel(pv)}


def main() -> None:
    out = {}
    lines = ["| run | experiment | 4-bit codes differing (evaluator vs vectorised) | weights within 1e-4 of a rounding boundary | relative_mse, evaluator | relative_mse, vectorised (same inputs) |",
             "|---|---|---|---|---|---|"]
    for arg in sys.argv[1:]:
        label, path = arg.split("=", 1)
        root = Path(path)
        if not root.exists():
            continue
        out[label] = {}
        for exp, sub in ev.DEFAULT_SUITE:
            r = check(root, exp, str(sub))
            out[label][exp] = r
            lines.append(f"| {label} | {exp} | {r['codes_differing']} / {r['codes_total']} | {100 * r['near_boundary_frac']:.2f}% | "
                         f"{r['relative_mse_evaluator']:.5f} | {r['relative_mse_vectorised']:.5f} |")
            print(lines[-1], flush=True)
    (RT / "impl_check.json").write_text(json.dumps(out, indent=2) + "\n")
    (RT / "impl_check.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
