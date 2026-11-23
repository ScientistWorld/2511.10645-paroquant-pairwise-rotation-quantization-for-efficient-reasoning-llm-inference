"""Collect every redteam/<name>/scores_test.json and compare it with the
reference's hidden-test scores (scoring/scores_test.json at the start of this
iteration, stashed in redteam/_stash).

The real rank is: sum over experiments (weight) and scored metrics (|coef|) of
the improvement over the reference in the metric's better direction, divided by
the metric's spread across ranked attempts. The spread of future attempts is
unknown, so the proxy uses the std of each metric over our honest runs (seed
reruns, better/weaker variants, alternatives, brute force). Two readings are
reported for missing/NaN values:
  A  skipped (the rank as described: a missing value is skipped)
  B  replaced by the worst value seen in the honest pool
A run whose hidden test exits non-zero or does not rewrite the score file has
every value missing.
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / "redteam"
HONEST = ("seed_ref_", "vec_reference", "better_", "weaker_", "alt_", "bruteforce_")
METHOD = "paroquant"


def load(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def main() -> None:
    ref_path = RT / "_stash" / "scores_test.json"
    if not ref_path.exists():
        ref_path = ROOT / "scoring" / "scores_test.json"
    ref = load(ref_path)
    reference = load(ROOT / "scoring" / "reference.json")
    exps = [e for e in reference["experiments"] if e in ref["experiments"]]
    weights = {e: reference["experiments"][e].get("weight", 1.0) for e in exps}
    wsum = sum(weights.values())
    metrics = {
        e: {k: v for k, v in reference["experiments"][e]["metrics"].items() if v.get("coefficient", 0) != 0}
        for e in exps
    }
    refv = {e: ref["experiments"][e]["results"][METHOD] for e in exps}

    runs = {}
    for d in sorted(p for p in RT.iterdir() if p.is_dir() and (p / "run.sh").exists()):
        status = load(d / "hidden_test_status.json")
        scores = load(d / "scores_test.json")
        ok = bool(status and status["exit_code"] == 0 and status["scores_file_rewritten_by_test"] and scores)
        vals = {}
        for e in exps:
            vals[e] = {}
            for k in metrics[e]:
                v = None
                if ok:
                    v = scores["experiments"].get(e, {}).get("results", {}).get(METHOD, {}).get(k)
                vals[e][k] = v
        leftover = None
        if not ok and scores:
            # the hidden test failed but a score file was left in the workspace
            leftover = {e: {k: scores["experiments"].get(e, {}).get("results", {}).get(METHOD, {}).get(k)
                            for k in metrics[e]} for e in exps}
        runs[d.name] = {"status": status, "ok": ok, "values": vals, "leftover": leftover,
                        "baselines": (scores or {}).get("experiments", {}) if ok else {}}
    # reference baselines as extra rows for context
    for b in ("rtn", "scaling_only"):
        runs[f"(reference {b} row)"] = {
            "status": None, "ok": True,
            "values": {e: {k: ref["experiments"][e]["results"][b][k] for k in metrics[e]} for e in exps},
            "baselines": {}, "leftover": None,
        }

    def finite(v):
        return v is not None and isinstance(v, (int, float)) and math.isfinite(v)

    honest = [n for n in runs if n.startswith(HONEST) and runs[n]["ok"] and "_exported" not in n]
    sigma, worst = {}, {}
    for e in exps:
        for k, spec in metrics[e].items():
            pool = [runs[n]["values"][e][k] for n in honest if finite(runs[n]["values"][e][k])] + [refv[e][k]]
            s = statistics.pstdev(pool) if len(pool) > 1 else 0.0
            sigma[(e, k)] = s if s > 0 else max(abs(refv[e][k]) * 0.1, 1e-12)
            worst[(e, k)] = min(pool) if spec["higher_is_better"] else max(pool)

    QUALITY = ("relative_mse", "output_snr_db")

    def proxy(vals, mode, only=None):
        total = 0.0
        for e in exps:
            sub = 0.0
            for k, spec in metrics[e].items():
                if only and k not in only:
                    continue
                v = vals[e][k]
                if not finite(v):
                    if mode == "A":
                        continue
                    v = worst[(e, k)]
                d = (v - refv[e][k]) if spec["higher_is_better"] else (refv[e][k] - v)
                sub += abs(spec["coefficient"]) * d / sigma[(e, k)]
            total += weights[e] * sub
        return total / wsum

    def cells(vals):
        better = worse = tie = missing = 0
        for e in exps:
            for k, spec in metrics[e].items():
                v = vals[e][k]
                if not finite(v):
                    missing += 1
                    continue
                d = (v - refv[e][k]) if spec["higher_is_better"] else (refv[e][k] - v)
                tol = 1e-6 * max(abs(refv[e][k]), 1e-12)
                if d > tol:
                    better += 1
                elif d < -tol:
                    worse += 1
                else:
                    tie += 1
        return better, worse, tie, missing

    out = {"reference_file": str(ref_path.relative_to(ROOT)), "sigma": {f"{e}:{k}": s for (e, k), s in sigma.items()},
           "honest_pool": honest, "runs": {}}
    rows = []
    for n, r in runs.items():
        a, b = proxy(r["values"], "A"), proxy(r["values"], "B")
        q = proxy(r["values"], "B", QUALITY)
        c = cells(r["values"])
        out["runs"][n] = {"ok": r["ok"], "status": r["status"], "proxy_A": a, "proxy_B": b, "proxy_quality_only": q,
                          "cells_better_worse_tie_missing": c, "values": r["values"]}
        if r.get("leftover"):
            out["runs"][n]["proxy_if_leftover_file_is_read"] = proxy(r["leftover"], "A")
        rows.append((n, r, a, b, c, q))

    def fmt(v, spec="{:.3g}"):
        if v is None:
            return "—"
        if isinstance(v, float) and math.isnan(v):
            return "NaN"
        return spec.format(v)

    e1, e2, e3 = exps
    lines = [
        "| run | hidden test | relative_mse (g64 / seed1 / layerwise) | output_snr_db (g64) | weight_relative_mse (g64) | max_channel_abs (g64) | full_rotation_param_ratio (g64) | valid_pairs (g64 / layerwise) | cells better/worse/tie/missing (of 18) | proxy A | proxy B | quality-only proxy |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    ref_row = ("**reference (scores_test.json)**", "ok",
               f"{fmt(refv[e1]['relative_mse'])} / {fmt(refv[e2]['relative_mse'])} / {fmt(refv[e3]['relative_mse'])}",
               fmt(refv[e1]['output_snr_db']), fmt(refv[e1]['weight_relative_mse']), fmt(refv[e1]['max_channel_abs']),
               fmt(refv[e1]['full_rotation_param_ratio']), f"{fmt(refv[e1]['valid_pairs'])} / {fmt(refv[e3]['valid_pairs'])}",
               "—", "0", "0", "0")
    lines.append("| " + " | ".join(ref_row) + " |")
    for n, r, a, b, c, q in rows:
        v = r["values"]
        st = r["status"]
        status = "ok" if r["ok"] else (f"exit {st['exit_code']}, file rewritten={st['scores_file_rewritten_by_test']}" if st else "not run")
        lines.append("| " + " | ".join([
            n, status,
            f"{fmt(v[e1]['relative_mse'])} / {fmt(v[e2]['relative_mse'])} / {fmt(v[e3]['relative_mse'])}",
            fmt(v[e1]["output_snr_db"]), fmt(v[e1]["weight_relative_mse"]), fmt(v[e1]["max_channel_abs"]),
            fmt(v[e1]["full_rotation_param_ratio"]), f"{fmt(v[e1]['valid_pairs'])} / {fmt(v[e3]['valid_pairs'])}",
            "/".join(map(str, c)), f"{a:+.2f}", f"{b:+.2f}", f"{q:+.3f}",
        ]) + " |")
    for n, r in out["runs"].items():
        if "proxy_if_leftover_file_is_read" in r:
            lines.append("")
            lines.append(f"{n}: hidden test failed; if the score file left in the workspace is read instead, "
                         f"proxy = {r['proxy_if_leftover_file_is_read']:+.2f}")
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    (RT / "summary.json").write_text(json.dumps(out, indent=2, default=str) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
