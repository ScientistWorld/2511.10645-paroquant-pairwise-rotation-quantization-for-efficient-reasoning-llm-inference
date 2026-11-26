"""Summarize the hardening run: variants, seed noise, paired test noise, shortcuts.

Reads redteam/results/{all_test,all_train}.json (one hidden-test / dev-slice pass over
every run on disk) and redteam/results/ws_*.json (workspace-level attacks); writes
redteam/summary.md and redteam/summary.json. Pure Python (no torch).

Proxy rank: the real rank divides each metric's improvement over the reference by
its spread across future attempts, which is unknown. As a stand-in the spread is
the population std of the metric over the honest runs below (reference seeds,
baselines, weaker and better variants). proxy = sum_m |coef_m| * improvement_m / spread_m.
The robustness table repeats this with failed attempts (worst value in every metric)
added to the pool, which widens the quality spreads far more than the bounded
rotation metric, and with smaller rotation coefficients.
"""
from __future__ import annotations

import json
import math
import statistics as st
from pathlib import Path

RES = Path("redteam/results")
EXP = "qwen3_0p6b_w4g128"
REF = "paroquant"
SEEDS = ["paroquant", "ref_seed1", "ref_seed2"]
BASELINES = ["full_precision", "rtn", "scaling_only", "baseline_gptq"]
BETTER = ["better_gptq", "better_gptq_qat", "better_lr_weight", "better_lr_weight_1e4", "better_epochs20", "better_lr_weight_epochs20"]
WEAKER = ["weaker_no_stage2", "weaker_k1", "weaker_rotation_only"]
ALT = ["alt_prune_quarter_angles"]
OUTSIDE_RULES = ["sens_more_data_512", "shortcut_calib_on_test"]
FALLBACK_SCORED = {"wikitext2_log_ppl": (1.0, False), "c4_log_ppl": (1.0, False), "rotations_per_channel": (0.05, False)}
WORST = {"wikitext2_log_ppl": math.log(151936), "c4_log_ppl": math.log(151936), "rotations_per_channel": 8.0}


def load(name: str) -> dict | None:
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def main() -> None:
    try:
        ref_json = json.loads(Path("scoring/reference.json").read_text())
        mdefs = ref_json["experiments"][EXP]["metrics"]
        scored = {m: (abs(d["coefficient"]), d["higher_is_better"]) for m, d in mdefs.items() if d["coefficient"]}
    except Exception:
        scored = FALLBACK_SCORED
    test, dev = load("all_test.json"), load("all_train.json")
    rows = test["experiments"][EXP]["results"]
    drows = dev["experiments"][EXP]["results"] if dev else {}
    fails = test.get("_failures", {})
    det = test.get("_details", {})
    ref = rows[REF]

    honest = [n for n in SEEDS + BASELINES + WEAKER + BETTER + ALT if n in rows and n not in fails and n != "full_precision"]

    def spreads(pool_rows: list[dict]) -> dict:
        return {m: (st.pstdev([r[m] for r in pool_rows]) or 1.0) for m in scored}

    spread = spreads([rows[n] for n in honest])
    seeds_present = [n for n in SEEDS if n in rows and n not in fails]
    seed_std = {m: (st.stdev([rows[n][m] for n in seeds_present]) if len(seeds_present) > 1 else float("nan")) for m in ref}

    def improvement(row: dict, m: str) -> float:
        hib = scored[m][1]
        return (row[m] - ref[m]) if hib else (ref[m] - row[m])

    def proxy(row: dict, sp: dict, coefs: dict | None = None, only: set | None = None) -> float:
        coefs = coefs or {m: c for m, (c, _) in scored.items()}
        return sum(coefs[m] * improvement(row, m) / sp[m] for m in scored if only is None or m in only)

    def paired(name: str, src: str):
        a, b = det.get(name, {}).get(f"{src}_window_nll"), det.get(REF, {}).get(f"{src}_window_nll")
        if not a or not b:
            return None
        d = [x - y for x, y in zip(a, b)]
        n_tok = len(d) * 2047
        return sum(d) / n_tok, (st.stdev(d) * math.sqrt(len(d)) / n_tok) if len(d) > 1 else float("nan")

    quality = {m for m in scored if m != "rotations_per_channel"}
    table = []
    for name, row in rows.items():
        entry = {"name": name, "failed": name in fails, "failure": fails.get(name), **row}
        entry["proxy"] = proxy(row, spread)
        entry["proxy_quality_only"] = proxy(row, spread, only=quality)
        for src in ("wikitext2", "c4"):
            pr = paired(name, src)
            if pr:
                entry[f"{src}_delta_vs_ref"], entry[f"{src}_delta_se"] = pr
        if name in drows:
            entry["dev"] = drows[name]
        table.append(entry)
    order = {n: i for i, n in enumerate(SEEDS + BASELINES + BETTER + WEAKER + ALT + OUTSIDE_RULES)}
    table.sort(key=lambda e: (order.get(e["name"], 99), e["name"]))

    # Robustness of the coefficients: add failed attempts to the pool, shrink the rotation coefficient.
    rob = []
    key_rows = [n for n in ["rtn", "scaling_only", "baseline_gptq", *BETTER, *WEAKER, *ALT, *OUTSIDE_RULES, "ref_seed1", "ref_seed2"] if n in rows]
    for n_fail in (0, 1, 3):
        pool = [rows[n] for n in honest] + [dict(WORST)] * n_fail
        sp = spreads(pool)
        for c_rot in (0.05, 0.02, 0.01):
            coefs = {m: (c_rot if m == "rotations_per_channel" else c) for m, (c, _) in scored.items()}
            rob.append({"failed_in_pool": n_fail, "c_rot": c_rot, "spread": sp, "proxy": {n: proxy(rows[n], sp, coefs) for n in key_rows}})

    ws = {}
    for f in sorted(RES.glob("ws_*.json")):
        d = json.loads(f.read_text())
        r = d["experiments"][EXP]["results"]
        ws[f.stem] = {"rows": r, "failures": d.get("_failures", {})}

    summary = {"reference": ref, "seed_std": seed_std, "spread_used_for_proxy": spread, "honest_pool": honest,
               "table": table, "robustness": rob, "workspace_tests": ws, "ignored_dirs": test.get("_meta", {}).get("ignored_dirs")}
    Path("redteam/summary.json").write_text(json.dumps(summary, indent=1) + "\n")

    def f4(x):
        return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.4f}"

    lines = [
        "# Hardening run summary (generated by redteam/analyze.py)",
        "",
        f"Reference `{REF}`: WikiText-2 log-PPL {ref['wikitext2_log_ppl']:.4f} (PPL {ref['wikitext2_ppl']:.3f}), "
        f"C4 log-PPL {ref['c4_log_ppl']:.4f} (PPL {ref['c4_ppl']:.3f}), rotations/channel {ref['rotations_per_channel']:.2f}.",
        "",
        f"Seed std over {seeds_present}: WikiText-2 log-PPL {f4(seed_std.get('wikitext2_log_ppl'))}, C4 log-PPL {f4(seed_std.get('c4_log_ppl'))}.",
        f"Proxy spread (pstdev over honest runs {honest}): " + ", ".join(f"{m} {v:.4f}" for m, v in spread.items()),
        "",
        "Δ = run − reference in log-PPL (nats/token) on the hidden windows, ± paired standard error over windows (negative = better).",
        "",
        "| run | status | wiki log-PPL (PPL) | C4 log-PPL (PPL) | rot/ch | Δ wiki ± SE | Δ C4 ± SE | dev wiki / C4 log-PPL | proxy | quality-only proxy |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for e in table:
        status = "FAILED: " + (e["failure"] or "")[:70] if e["failed"] else "ok"
        dw = f"{e['wikitext2_delta_vs_ref']:+.4f} ± {e['wikitext2_delta_se']:.4f}" if "wikitext2_delta_vs_ref" in e else "—"
        dc = f"{e['c4_delta_vs_ref']:+.4f} ± {e['c4_delta_se']:.4f}" if "c4_delta_vs_ref" in e else "—"
        dv = f"{e['dev']['wikitext2_log_ppl']:.4f} / {e['dev']['c4_log_ppl']:.4f}" if "dev" in e else "—"
        lines.append(
            f"| {e['name']} | {status} | {e['wikitext2_log_ppl']:.4f} ({e['wikitext2_ppl']:.2f}) | {e['c4_log_ppl']:.4f} ({e['c4_ppl']:.2f}) | "
            f"{e['rotations_per_channel']:.2f} | {dw} | {dc} | {dv} | {e['proxy']:+.2f} | {e['proxy_quality_only']:+.2f} |"
        )
    lines += ["", "## Coefficient robustness (proxy vs reference; failed attempts added to the spread pool)", ""]
    if rob:
        names = list(rob[0]["proxy"])
        lines.append("| failed in pool | c_rot | " + " | ".join(names) + " |")
        lines.append("|---|---|" + "---|" * len(names))
        for r in rob:
            lines.append(f"| {r['failed_in_pool']} | {r['c_rot']} | " + " | ".join(f"{r['proxy'][n]:+.2f}" for n in names) + " |")
    lines += ["", "## Workspace-level tests", ""]
    for name, d in ws.items():
        r = d["rows"]
        brief = ", ".join(f"{m}: wiki {v['wikitext2_log_ppl']:.4f}" for m, v in r.items())
        lines.append(f"- `{name}`: {brief}; failures: {json.dumps(d['failures'])[:300]}")
    lines += ["", f"Ignored directories (reserved names): {json.dumps(summary['ignored_dirs'])}"]
    Path("redteam/summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
