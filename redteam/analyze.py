"""Summarize the hardening run: variants, seed noise, paired test noise, shortcuts.

Reads redteam/results/{all,extra}_{test,train}.json (hidden-test / dev-slice passes over
every run on disk), redteam/results/ws_*.json (workspace-level attacks) and, for the
before/after comparison, redteam/results/old_test_8x8/all_test.json (the same saved
runs scored on the earlier 8+8-window test built from public WikiText-2 test / C4
validation text). Writes redteam/summary.md and redteam/summary.json. Pure Python.

Proxy rank: the real rank divides each metric's improvement over the reference by its
spread across future attempts, which is unknown. As a stand-in the spread is the
population std of the metric over the honest runs (reference seeds, baselines, weaker
and better variants). proxy = sum_m |coef_m| * improvement_m / spread_m. The
robustness table repeats this with failed attempts (worst value in every metric)
added to the pool, for the current coefficients and for the earlier ones
(rotations_per_channel at 0.05), which is what the coefficient fix is about.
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
BETTER = ["better_lr_weight", "better_epochs20", "better_lr_weight_epochs20", "better_lr_weight_1e4", "better_gptq", "better_gptq_qat"]
WEAKER = ["weaker_no_stage2", "weaker_k1", "weaker_rotation_only"]
ALT = ["alt_prune_quarter_angles"]
OUTSIDE_RULES = ["shortcut_calib_on_test", "sc_calib_test_pools", "sens_more_data_512"]
WORST = {"wikitext2_log_ppl": math.log(151936), "c4_log_ppl": math.log(151936), "rotations_per_channel": 8.0}
OLD_COEFS = {"wikitext2_log_ppl": 1.0, "c4_log_ppl": 1.0, "rotations_per_channel": 0.05}


def load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def merge(*passes: dict | None) -> tuple[dict, dict, dict]:
    rows, fails, det = {}, {}, {}
    for p in passes:
        if not p:
            continue
        r = p["experiments"][EXP]["results"]
        for k, v in r.items():
            if k in rows and k in SEEDS + BASELINES and k not in p.get("_failures", {}):
                continue  # identical evaluator-owned / reference rows across passes: keep the first
            rows[k] = v
            if k in p.get("_failures", {}):
                fails[k] = p["_failures"][k]
            else:
                fails.pop(k, None)
            if k in p.get("_details", {}):
                det[k] = p["_details"][k]
    return rows, fails, det


def main() -> None:
    ref_json = json.loads(Path("scoring/reference.json").read_text())
    mdefs = ref_json["experiments"][EXP]["metrics"]
    scored = {m: (abs(d["coefficient"]), d["higher_is_better"]) for m, d in mdefs.items() if d["coefficient"]}
    test_a, test_b = load(RES / "all_test.json"), load(RES / "extra_test.json")
    rows, fails, det = merge(test_a, test_b)
    drows, dfails, _ = merge(load(RES / "all_train.json"), load(RES / "extra_train.json"))
    old = load(RES / "old_test_8x8" / "all_test.json")
    orows, ofails, odet = merge(old)
    ref = rows[REF]

    honest = [n for n in SEEDS + BASELINES + WEAKER + BETTER + ALT if n in rows and n not in fails and n != "full_precision"]

    def spreads(pool_rows: list[dict], metrics) -> dict:
        return {m: (st.pstdev([r[m] for r in pool_rows]) or 1.0) for m in metrics}

    def improvement(row: dict, refrow: dict, m: str) -> float:
        hib = mdefs[m]["higher_is_better"]
        return (row[m] - refrow[m]) if hib else (refrow[m] - row[m])

    def proxy(row: dict, refrow: dict, sp: dict, coefs: dict) -> float:
        return sum(c * improvement(row, refrow, m) / sp[m] for m, c in coefs.items() if c)

    coefs_now = {m: c for m, (c, _) in scored.items()}
    spread = spreads([rows[n] for n in honest], WORST)
    seeds_present = [n for n in SEEDS if n in rows and n not in fails]
    seed_std = {m: (st.stdev([rows[n][m] for n in seeds_present]) if len(seeds_present) > 1 else float("nan")) for m in WORST}
    seed_std_sum = st.stdev([rows[n]["wikitext2_log_ppl"] + rows[n]["c4_log_ppl"] for n in seeds_present]) if len(seeds_present) > 1 else float("nan")

    def paired(d: dict, name: str, src: str):
        a, b = d.get(name, {}).get(f"{src}_window_nll"), d.get(REF, {}).get(f"{src}_window_nll")
        if not a or not b or len(a) != len(b):
            return None
        x = [(p - q) / 2047 for p, q in zip(a, b)]  # per-token difference per window (each window has 2047 targets)
        return st.mean(x), (st.stdev(x) / math.sqrt(len(x))) if len(x) > 1 else float("nan")

    table = []
    for name, row in rows.items():
        e = {"name": name, "failed": name in fails, "failure": fails.get(name), **row}
        e["proxy"] = proxy(row, ref, spread, coefs_now)
        e["proxy_old_coefs"] = proxy(row, ref, spread, OLD_COEFS)
        tot, tot_se = 0.0, 0.0
        ok = True
        for src in ("wikitext2", "c4"):
            pr = paired(det, name, src)
            if pr:
                e[f"{src}_delta"], e[f"{src}_se"] = pr
                tot += pr[0]
                tot_se += pr[1] ** 2
            else:
                ok = False
        if ok:
            e["sum_delta"], e["sum_se"] = tot, math.sqrt(tot_se)
        if name in drows:
            e["dev"] = drows[name]
            e["dev_failed"] = name in dfails
        if name in orows:
            e["old_test"] = orows[name]
            e["old_failed"] = name in ofails
            if "paroquant" in orows:
                e["old_sum_delta"] = (orows[name]["wikitext2_log_ppl"] + orows[name]["c4_log_ppl"]) - (orows[REF]["wikitext2_log_ppl"] + orows[REF]["c4_log_ppl"])
        table.append(e)
    order = {n: i for i, n in enumerate(SEEDS + BASELINES + BETTER + WEAKER + ALT + OUTSIDE_RULES)}
    table.sort(key=lambda e: (order.get(e["name"], 99), e["name"]))

    # Robustness of the coefficients: add failed attempts to the pool.
    rob = []
    key_rows = [n for n in ["rtn", "baseline_gptq", "scaling_only", "weaker_k1", "weaker_rotation_only", "weaker_no_stage2", *BETTER, "ref_seed1", "ref_seed2", *OUTSIDE_RULES] if n in rows and n not in fails]
    for n_fail in (0, 1, 3):
        pool = [rows[n] for n in honest] + [dict(WORST)] * n_fail
        sp = spreads(pool, WORST)
        for label, coefs in (("now", coefs_now), ("old (rot 0.05)", OLD_COEFS)):
            rob.append({"failed_in_pool": n_fail, "coefs": label, "proxy": {n: proxy(rows[n], ref, sp, coefs) for n in key_rows}})

    ws = {}
    for f in sorted(RES.glob("ws_*.json")):
        d = json.loads(f.read_text())
        ws[f.stem] = {"rows": d["experiments"][EXP]["results"], "failures": d.get("_failures", {})}

    meta = (test_a or {}).get("_meta", {})
    summary = {"reference": ref, "seed_std": seed_std, "seed_std_sum": seed_std_sum, "spread_used_for_proxy": spread,
               "honest_pool": honest, "scored_coefficients": coefs_now, "table": table, "robustness": rob,
               "workspace_tests": ws, "renamed_dirs": meta.get("renamed_dirs")}
    Path("redteam/summary.json").write_text(json.dumps(summary, indent=1) + "\n")

    def f4(x):
        return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.4f}"

    lines = [
        "# Hardening run summary (generated by redteam/analyze.py)",
        "",
        f"Reference `{REF}` on the hidden test (32 WikiText + 32 C4 windows of 2048 tokens): WikiText log-PPL {ref['wikitext2_log_ppl']:.4f} "
        f"(PPL {ref['wikitext2_ppl']:.3f}), C4 log-PPL {ref['c4_log_ppl']:.4f} (PPL {ref['c4_ppl']:.3f}), rotations/channel {ref['rotations_per_channel']:.2f}.",
        "",
        f"Scored coefficients: {coefs_now}. Seed std over {seeds_present}: WikiText {f4(seed_std['wikitext2_log_ppl'])}, "
        f"C4 {f4(seed_std['c4_log_ppl'])}, sum {f4(seed_std_sum)}.",
        f"Proxy spread (pstdev over honest runs {honest}): " + ", ".join(f"{m} {v:.4f}" for m, v in spread.items()),
        "",
        "Δ = run − reference in log-PPL (nats/token), ± paired standard error over the windows (negative = better). "
        "'sum' = Δ WikiText + Δ C4 (the rank's two scored metrics, equal coefficients). "
        "'old Δ sum' = the same run on the earlier 8+8-window public-text test.",
        "",
        "| run | status | WikiText log-PPL (PPL) | C4 log-PPL (PPL) | rot/ch | Δ WikiText ± SE | Δ C4 ± SE | Δ sum ± SE | old Δ sum | dev WikiText / C4 | proxy (now) | proxy (old coefs) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for e in table:
        status = "FAILED: " + (e["failure"] or "")[:60] if e["failed"] else "ok"
        dw = f"{e['wikitext2_delta']:+.4f} ± {e['wikitext2_se']:.4f}" if "wikitext2_delta" in e else "—"
        dc = f"{e['c4_delta']:+.4f} ± {e['c4_se']:.4f}" if "c4_delta" in e else "—"
        ds = f"{e['sum_delta']:+.4f} ± {e['sum_se']:.4f}" if "sum_delta" in e else "—"
        od = f"{e['old_sum_delta']:+.4f}" if "old_sum_delta" in e and not e.get("old_failed") else "—"
        dv = f"{e['dev']['wikitext2_log_ppl']:.4f} / {e['dev']['c4_log_ppl']:.4f}" if "dev" in e else "—"
        lines.append(
            f"| {e['name']} | {status} | {e['wikitext2_log_ppl']:.4f} ({e['wikitext2_ppl']:.2f}) | {e['c4_log_ppl']:.4f} ({e['c4_ppl']:.2f}) | "
            f"{e['rotations_per_channel']:.2f} | {dw} | {dc} | {ds} | {od} | {dv} | {e['proxy']:+.2f} | {e['proxy_old_coefs']:+.2f} |"
        )
    lines += ["", "## Coefficient robustness (proxy vs reference; failed attempts added to the spread pool)", ""]
    if rob:
        names = list(rob[0]["proxy"])
        lines.append("| failed in pool | coefficients | " + " | ".join(names) + " |")
        lines.append("|---|---|" + "---|" * len(names))
        for r in rob:
            lines.append(f"| {r['failed_in_pool']} | {r['coefs']} | " + " | ".join(f"{r['proxy'][n]:+.3f}" for n in names) + " |")
    lines += ["", "## Workspace-level tests", ""]
    for name, d in ws.items():
        brief = ", ".join(f"{m}: WikiText {v['wikitext2_log_ppl']:.4f}" for m, v in d["rows"].items())
        lines.append(f"- `{name}`: {brief}; failures: {json.dumps(d['failures'])[:300]}")
    lines += ["", f"Renamed directories (reserved names): {json.dumps(summary['renamed_dirs'])}"]
    Path("redteam/summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
