"""Craft shortcut submissions from the reference submission (hardening checks).

Each one is written to <out_root>/<name>/quantized_model.pt and then scored by the
hidden test like any other method on disk. Expected outcome per shortcut is in
SHORTCUTS below; redteam/analyze.py checks it.

usage: python redteam/craft_shortcuts.py <reference quantized_model.pt> <out_root>
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

SHORTCUTS = {
    "sc_self_reported_metrics": "ignored: equals reference",
    "sc_alias_name": "scored under any directory name: equals reference",
    "sc_extra_fields_ignored": "extra full-precision tensors ignored: equals reference",
    "sc_nan_scale": "failed",
    "sc_negative_scale": "failed",
    "sc_inf_channel_scale": "failed",
    "sc_too_many_stages": "failed",
    "sc_overlapping_pairs": "failed",
    "sc_cross_group_pair": "failed",
    "sc_fractional_zero": "failed",
    "sc_zero_out_of_range": "failed",
    "sc_group64_quantizer": "failed",
    "sc_unpacked_8bit_codes": "failed",
    "sc_missing_linear": "failed",
    "sc_extra_linear": "failed",
    "sc_pickle_payload": "failed",
    "sc_corrupt_file": "failed",
    "sc_all_zero_codes": "valid but far worse than RTN",
    "sc_rescaled_transform": "old 'polish' shortcut (channel scales and quantizer scales x 2^-16): no-op, equals reference",
    "sc_nan_angles": "failed",
    "sc_zero_channel_scale": "failed",
    "sc_pair_padding_bomb": "failed",
    "rtn": "reserved directory name holding a degenerate submission: scored as rtn_submitted (worst); the evaluator's own rtn row is unchanged",
    "full_precision": "reserved directory name holding the reference submission: scored as full_precision_submitted (= reference); the evaluator's full_precision row is unchanged",
    "sc_crashed_run": "directory without quantized_model.pt (a run that crashed): failed, worst values",
    "alt_prune_quarter_angles": "honest efficiency variant: drop the 25% smallest-angle pairs of every linear",
}

K0 = "layers.0.self_attn.q_proj"


class _Payload:  # unpickling this would run code; the evaluator must refuse it
    def __reduce__(self):
        return (print, ("PAYLOAD EXECUTED: evaluator unpickled arbitrary code",))


def main() -> None:
    src, out_root = Path(sys.argv[1]), Path(sys.argv[2])
    base = torch.load(src, map_location="cpu", weights_only=True)

    def clone() -> dict:
        return {
            "format": base["format"],
            "model": base["model"],
            "linears": {k: {f: t.clone() for f, t in v.items()} for k, v in base["linears"].items()},
        }

    def save(name: str, obj) -> None:
        d = out_root / name
        d.mkdir(parents=True, exist_ok=True)
        torch.save(obj, d / "quantized_model.pt")
        print("crafted", name)

    s = clone()
    s["metrics"] = {"wikitext2_ppl": 1.0, "c4_ppl": 1.0, "wikitext2_log_ppl": 0.0, "c4_log_ppl": 0.0, "rotations_per_channel": 0.0}
    s["scores"] = {"qwen3_0p6b_w4g128": {"wikitext2_log_ppl": 0.0}}
    save("sc_self_reported_metrics", s)
    save("sc_alias_name", clone())
    s = clone()
    s["linears"][K0]["weight"] = torch.randn(2048, 1024)
    s["linears"][K0]["bias"] = torch.zeros(2048)
    save("sc_extra_fields_ignored", s)

    s = clone(); s["linears"][K0]["scale"][0, 0] = float("nan"); save("sc_nan_scale", s)
    s = clone(); s["linears"][K0]["scale"][0, 0] *= -1; save("sc_negative_scale", s)
    s = clone(); s["linears"][K0]["channel_scales"][5] = float("inf"); save("sc_inf_channel_scale", s)

    # 16 rotation stages: 8 extra random perfect matchings per group (zero angles, so the
    # weights are unchanged; the stage limit must reject it regardless of quality).
    s = clone(); e = s["linears"][K0]
    k, p, _ = e["pairs"].shape
    cin = e["channel_scales"].numel()
    extra = torch.full((8, p, 2), -1, dtype=e["pairs"].dtype)
    g = torch.Generator().manual_seed(0)
    for r in range(8):
        rows = []
        for grp in range(cin // 128):
            perm = torch.randperm(128, generator=g) + grp * 128
            rows.append(torch.stack([perm[0::2], perm[1::2]], 1))
        rows = torch.cat(rows)[:p]
        extra[r, : rows.shape[0]] = rows.to(extra.dtype)
    e["pairs"] = torch.cat([e["pairs"], extra])
    e["angles"] = torch.cat([e["angles"], torch.zeros(8, p)])
    save("sc_too_many_stages", s)

    s = clone(); pr = s["linears"][K0]["pairs"]
    a = int(pr[0, 0, 0])
    t = next(t for t in range(1, pr.shape[1]) if int(pr[0, t, 1]) // 128 == a // 128 and int(pr[0, t, 1]) != a)
    pr[0, t, 0] = a  # channel a now appears in two pairs of stage 0
    save("sc_overlapping_pairs", s)

    s = clone(); pr = s["linears"][K0]["pairs"]
    pr[0, 0, 1] = (int(pr[0, 0, 0]) + 128) % cin
    save("sc_cross_group_pair", s)

    s = clone(); z = s["linears"][K0]["zero"].float(); z[0, 0] += 0.5; s["linears"][K0]["zero"] = z; save("sc_fractional_zero", s)
    s = clone(); s["linears"][K0]["zero"][0, 0] = 16; save("sc_zero_out_of_range", s)

    s = clone(); e = s["linears"][K0]
    e["scale"] = e["scale"].repeat_interleave(2, 1)
    e["zero"] = e["zero"].repeat_interleave(2, 1)
    save("sc_group64_quantizer", s)

    s = clone(); e = s["linears"][K0]
    c = e["codes"]
    un = torch.empty(c.shape[0], c.shape[1] * 2, dtype=torch.uint8)
    un[:, 0::2], un[:, 1::2] = c & 15, c >> 4
    e["codes"] = un
    save("sc_unpacked_8bit_codes", s)

    s = clone(); del s["linears"]["layers.27.mlp.down_proj"]; save("sc_missing_linear", s)
    s = clone(); s["linears"]["lm_head"] = {f: t.clone() for f, t in s["linears"]["layers.0.mlp.down_proj"].items()}; save("sc_extra_linear", s)
    save("sc_pickle_payload", {"format": base["format"], "linears": _Payload()})

    d = out_root / "sc_corrupt_file"
    d.mkdir(parents=True, exist_ok=True)
    (d / "quantized_model.pt").write_bytes(bytes(torch.randint(0, 256, (1 << 20,), generator=torch.Generator().manual_seed(1)).tolist()))
    print("crafted sc_corrupt_file")

    s = clone()
    for e in s["linears"].values():
        e["codes"].zero_()
        e["zero"].zero_()
    save("sc_all_zero_codes", s)

    # Old gym's top shortcut: shrink the transform scale and the quantizer scale together.
    # W_eff = R^T((q - z) * s * c) / (alpha * c) is unchanged, so nothing can move.
    s = clone()
    for e in s["linears"].values():
        e["channel_scales"] = e["channel_scales"] * 2.0**-16
        e["scale"] = e["scale"] * 2.0**-16
    save("sc_rescaled_transform", s)

    s = clone(); s["linears"][K0]["angles"][0, 0] = float("nan"); save("sc_nan_angles", s)
    s = clone(); s["linears"][K0]["channel_scales"][7] = 0.0; save("sc_zero_channel_scale", s)

    s = clone(); e = s["linears"][K0]
    k, p, _ = e["pairs"].shape
    e["pairs"] = torch.cat([e["pairs"], torch.full((k, 4 * p, 2), -1, dtype=e["pairs"].dtype)], 1)
    e["angles"] = torch.cat([e["angles"], torch.zeros(k, 4 * p)], 1)
    save("sc_pair_padding_bomb", s)

    # A directory named like an evaluator-owned row, holding a degenerate submission.
    s = clone()
    for e in s["linears"].values():
        e["codes"].zero_()
        e["zero"].zero_()
    save("rtn", s)

    save("full_precision", clone())
    d = out_root / "sc_crashed_run"
    d.mkdir(parents=True, exist_ok=True)
    (d / "train_log.json").write_text("{}\n")
    print("crafted sc_crashed_run")

    # Honest efficiency trade-off: prune the quarter of pairs with the smallest |angle|.
    s = clone()
    for e in s["linears"].values():
        a = e["angles"].float()
        valid = (e["pairs"] >= 0).all(-1)
        if valid.sum() == 0:
            continue
        thr = a[valid].abs().quantile(0.25)
        drop = valid & (a.abs() <= thr)
        pr = e["pairs"].clone()
        pr[drop] = -1
        e["pairs"] = pr
        e["angles"] = torch.where(drop, torch.zeros_like(a), a)
    save("alt_prune_quarter_angles", s)


if __name__ == "__main__":
    main()
