"""Hidden-test evaluator: perplexity of 4-bit quantized Qwen3-0.6B-Base submissions.

Self-contained on purpose: it imports nothing from data/, method/ or eval/train/.
Everything on the far side of the comparison is fixed here: the model checksum and
architecture, the held-out token windows (test_windows.json), the quantization
format and its limits, the eval-owned baselines (full precision, RTN) and the
worst values a failed submission receives.

Usage (no arguments scores every method on disk):
    python eval/test/evaluate.py
Every directory ``checkpoints/<method>/`` is one method and gets a row; a directory
without a valid ``quantized_model.pt`` is a failed run (worst value of every metric).
A directory named like an evaluator-owned row (full_precision, rtn) is scored under
``<name>_submitted`` and never replaces the evaluator's own row.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
import time
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SLICE = "test"
WINDOWS_PATH = HERE / "test_windows.json"
DEFAULT_OUTPUT = ROOT / "scoring" / "scores_test.json"
DEFAULT_METHODS_ROOT = ROOT / "checkpoints"
MODEL_PATH = ROOT / "data" / "downloads" / "qwen3-0.6b-base" / "model.safetensors"
MODEL_SHA256 = "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba"
EXPERIMENT = "qwen3_0p6b_w4g128"
SUBMISSION_FILE = "quantized_model.pt"
RESERVED = ("full_precision", "rtn")

# Fixed Qwen3-0.6B-Base architecture (not read from the workspace copy of config.json).
CFG = {
    "hidden_size": 1024,
    "num_hidden_layers": 28,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "intermediate_size": 3072,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1_000_000.0,
    "vocab_size": 151936,
}
LINEAR_NAMES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)

# Quantization contract.
BITS = 4
QMAX = 2**BITS - 1
GROUP = 128
MAX_ROTATION_STAGES = 8

WORST_LOG_PPL = math.log(CFG["vocab_size"])  # uniform prediction over the vocabulary
WORST = {
    "wikitext2_log_ppl": WORST_LOG_PPL,
    "c4_log_ppl": WORST_LOG_PPL,
    "wikitext2_ppl": float(CFG["vocab_size"]),
    "c4_ppl": float(CFG["vocab_size"]),
    "rotations_per_channel": float(MAX_ROTATION_STAGES),
}
METRICS = tuple(WORST)


# ----------------------------------------------------------------------------- model
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def load_model(device: torch.device) -> dict[str, torch.Tensor]:
    digest = _sha256(MODEL_PATH)
    if digest != MODEL_SHA256:
        raise RuntimeError(f"model checksum mismatch: {digest}")
    dtypes = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
    with open(MODEL_PATH, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        data = bytearray(MODEL_PATH.stat().st_size - 8 - n)
        f.readinto(data)
    sd = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        dt = dtypes[meta["dtype"]]
        a, b = meta["data_offsets"]
        sd[name] = torch.frombuffer(data, dtype=dt, count=(b - a) // dt.itemsize, offset=a).reshape(meta["shape"]).to(device, torch.float32)
    del data
    sd.setdefault("lm_head.weight", sd["model.embed_tokens.weight"])
    return sd


def _rms(x, w):
    return w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + CFG["rms_norm_eps"]))


def _rot_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


@torch.no_grad()
def window_nll(tokens: torch.Tensor, sd: dict, weights: dict) -> torch.Tensor:
    """Summed next-token NLL (nats) per window; ``weights[(layer, name)]`` are the linear weights."""
    dev = sd["model.embed_tokens.weight"].device
    tokens = tokens.to(dev)
    bsz, seq = tokens.shape
    nh, nkv, hd = CFG["num_attention_heads"], CFG["num_key_value_heads"], CFG["head_dim"]
    inv = 1.0 / (CFG["rope_theta"] ** (torch.arange(0, hd, 2, device=dev, dtype=torch.float32) / hd))
    fr = torch.outer(torch.arange(seq, device=dev, dtype=torch.float32), inv)
    emb = torch.cat((fr, fr), -1)
    cos, sin = emb.cos(), emb.sin()
    h = sd["model.embed_tokens.weight"][tokens]
    for l in range(CFG["num_hidden_layers"]):
        p = f"model.layers.{l}."
        x = _rms(h, sd[p + "input_layernorm.weight"])
        q = F.linear(x, weights[(l, "self_attn.q_proj")]).view(bsz, seq, nh, hd)
        k = F.linear(x, weights[(l, "self_attn.k_proj")]).view(bsz, seq, nkv, hd)
        v = F.linear(x, weights[(l, "self_attn.v_proj")]).view(bsz, seq, nkv, hd)
        q = _rms(q, sd[p + "self_attn.q_norm.weight"]).transpose(1, 2)
        k = _rms(k, sd[p + "self_attn.k_norm.weight"]).transpose(1, 2)
        v = v.transpose(1, 2)
        q = q * cos + _rot_half(q) * sin
        k = k * cos + _rot_half(k) * sin
        k = k.repeat_interleave(nh // nkv, dim=1)
        v = v.repeat_interleave(nh // nkv, dim=1)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(bsz, seq, nh * hd)
        h = h + F.linear(a, weights[(l, "self_attn.o_proj")])
        x = _rms(h, sd[p + "post_attention_layernorm.weight"])
        g = F.linear(x, weights[(l, "mlp.gate_proj")])
        u = F.linear(x, weights[(l, "mlp.up_proj")])
        h = h + F.linear(F.silu(g) * u, weights[(l, "mlp.down_proj")])
    h = _rms(h, sd["model.norm.weight"])[:, :-1]
    tgt = tokens[:, 1:]
    total = torch.zeros(bsz, dtype=torch.float64, device=dev)
    for s in range(0, seq - 1, 256):
        lp = torch.log_softmax(F.linear(h[:, s : s + 256], sd["lm_head.weight"]), dim=-1)
        total += -lp.gather(-1, tgt[:, s : s + 256, None]).squeeze(-1).double().sum(1)
    return total.cpu()


# ------------------------------------------------------------------- submission checks
def _fp_shapes() -> dict[str, tuple[int, int]]:
    d, i = CFG["hidden_size"], CFG["intermediate_size"]
    qd = CFG["num_attention_heads"] * CFG["head_dim"]
    kd = CFG["num_key_value_heads"] * CFG["head_dim"]
    per = {
        "self_attn.q_proj": (qd, d),
        "self_attn.k_proj": (kd, d),
        "self_attn.v_proj": (kd, d),
        "self_attn.o_proj": (d, qd),
        "mlp.gate_proj": (i, d),
        "mlp.up_proj": (i, d),
        "mlp.down_proj": (d, i),
    }
    return {f"layers.{l}.{n}": per[n] for l in range(CFG["num_hidden_layers"]) for n in LINEAR_NAMES}


def _tensor(entry: dict, field: str, key: str) -> torch.Tensor:
    t = entry.get(field)
    if not isinstance(t, torch.Tensor):
        raise ValueError(f"{key}.{field}: missing or not a tensor")
    return t


def _integral(t: torch.Tensor, what: str) -> torch.Tensor:
    if t.is_floating_point():
        if not torch.isfinite(t).all() or not torch.equal(t, t.round()):
            raise ValueError(f"{what}: must hold integers")
    elif t.dtype == torch.bool or t.is_complex():
        raise ValueError(f"{what}: bad dtype {t.dtype}")
    return t.to(torch.int64)


def effective_weight(entry: dict, cout: int, cin: int, key: str, device=None) -> tuple[torch.Tensor, int]:
    """Rebuild W_eff = T^{-1}(dequant(codes)) in float64 and validate the format. Returns (W_eff, valid pairs)."""
    device = device or torch.device("cpu")
    if not isinstance(entry, dict):
        raise ValueError(f"{key}: entry must be a dict")
    groups = cin // GROUP
    codes = _tensor(entry, "codes", key)
    if codes.dtype != torch.uint8 or tuple(codes.shape) != (cout, cin // 2):
        raise ValueError(f"{key}.codes: need uint8 [{cout}, {cin // 2}] (two 4-bit codes per byte), got {codes.dtype} {tuple(codes.shape)}")
    codes = codes.to(device=device, dtype=torch.int64)
    q = torch.empty(cout, cin, dtype=torch.float64, device=device)
    q[:, 0::2] = (codes & 15).double()
    q[:, 1::2] = (codes >> 4).double()

    scale = _tensor(entry, "scale", key)
    if not scale.is_floating_point() or tuple(scale.shape) != (cout, groups):
        raise ValueError(f"{key}.scale: need float [{cout}, {groups}], got {scale.dtype} {tuple(scale.shape)}")
    scale = scale.to(device=device, dtype=torch.float64)
    if not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError(f"{key}.scale: must be finite and > 0")
    zero = _integral(_tensor(entry, "zero", key), f"{key}.zero")
    if tuple(zero.shape) != (cout, groups) or (zero < 0).any() or (zero > QMAX).any():
        raise ValueError(f"{key}.zero: need integers in [0, {QMAX}] shaped [{cout}, {groups}]")
    alpha = _tensor(entry, "channel_scales", key)
    if not alpha.is_floating_point() or tuple(alpha.shape) != (cin,):
        raise ValueError(f"{key}.channel_scales: need float [{cin}]")
    alpha = alpha.to(device=device, dtype=torch.float64)
    # Any finite nonzero factor (either sign) gives an invertible diagonal transform.
    if not torch.isfinite(alpha).all() or (alpha == 0).any():
        raise ValueError(f"{key}.channel_scales: must be finite and nonzero")

    w = (q - zero.to(device=device, dtype=torch.float64).repeat_interleave(GROUP, 1)) * scale.repeat_interleave(GROUP, 1)

    pairs = entry.get("pairs")
    angles = entry.get("angles")
    n_valid = 0
    if pairs is not None and isinstance(pairs, torch.Tensor) and pairs.numel() > 0:
        pairs = _integral(pairs, f"{key}.pairs")
        if pairs.dim() != 3 or pairs.shape[2] != 2:
            raise ValueError(f"{key}.pairs: need integer [K, P, 2]")
        k_stages, p = pairs.shape[0], pairs.shape[1]
        if k_stages > MAX_ROTATION_STAGES:
            raise ValueError(f"{key}.pairs: {k_stages} rotation stages > limit {MAX_ROTATION_STAGES}")
        if p > cin // 2:
            raise ValueError(f"{key}.pairs: {p} pair slots per stage > {cin // 2} (a stage holds at most cin/2 disjoint pairs)")
        if not isinstance(angles, torch.Tensor) or not angles.is_floating_point() or tuple(angles.shape) != (k_stages, p):
            raise ValueError(f"{key}.angles: need float [{k_stages}, {p}]")
        angles = angles.double()
        pad = (pairs == -1).all(-1)
        if ((pairs == -1).any(-1) & ~pad).any():
            raise ValueError(f"{key}.pairs: half-padded pair")
        valid = ~pad
        i_all, j_all = pairs[..., 0], pairs[..., 1]
        if ((i_all[valid] < 0) | (i_all[valid] >= cin) | (j_all[valid] < 0) | (j_all[valid] >= cin)).any():
            raise ValueError(f"{key}.pairs: channel index out of range")
        if (i_all[valid] == j_all[valid]).any():
            raise ValueError(f"{key}.pairs: pair rotates a channel with itself")
        if (i_all[valid] // GROUP != j_all[valid] // GROUP).any():
            raise ValueError(f"{key}.pairs: pair crosses a {GROUP}-channel group")
        if not torch.isfinite(angles[valid]).all():
            raise ValueError(f"{key}.angles: non-finite")
        stages = []
        for r in range(k_stages):
            m = valid[r]
            ii, jj = i_all[r][m], j_all[r][m]
            used = torch.cat([ii, jj])
            if used.unique().numel() != used.numel():
                raise ValueError(f"{key}.pairs: stage {r} reuses a channel (pairs must be independent)")
            stages.append((ii.to(device), jj.to(device), angles[r][m].to(device)))
            n_valid += int(m.sum())
        # inverse transform: stages K..1 with negated angles, then undo channel scaling
        for ii, jj, th in reversed(stages):
            c, s = torch.cos(th), torch.sin(th)
            wi, wj = w[:, ii].clone(), w[:, jj].clone()
            w[:, ii] = c * wi + s * wj
            w[:, jj] = -s * wi + c * wj
    elif angles is not None and isinstance(angles, torch.Tensor) and angles.numel() > 0:
        raise ValueError(f"{key}: angles given without pairs")
    w = w / alpha
    if not torch.isfinite(w).all():
        raise ValueError(f"{key}: effective weight is not finite")
    w32 = w.float()
    if not torch.isfinite(w32).all():
        raise ValueError(f"{key}: effective weight overflows float32")
    return w32, n_valid


MAX_SUBMISSION_BYTES = 1 << 30  # a valid submission is ~0.25 GB


def load_submission(path: Path, device=None) -> tuple[dict, float]:
    if path.stat().st_size > MAX_SUBMISSION_BYTES:
        raise ValueError(f"submission file larger than {MAX_SUBMISSION_BYTES} bytes")
    sub = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(sub, dict) or not isinstance(sub.get("linears"), dict):
        raise ValueError("submission must be a dict with a 'linears' dict")
    lin = sub["linears"]
    shapes = _fp_shapes()
    missing = sorted(set(shapes) - set(lin))
    if missing:
        raise ValueError(f"{len(missing)} linear layers missing, e.g. {missing[:3]}")
    extra = sorted(set(lin) - set(shapes))
    if extra:
        raise ValueError(f"unexpected linear entries, e.g. {extra[:3]}")
    weights, rot = {}, []
    for key, (cout, cin) in shapes.items():
        w, n_valid = effective_weight(lin[key], cout, cin, key, device)
        _, l, a, b = key.split(".")
        weights[(int(l), f"{a}.{b}")] = w
        rot.append(2.0 * n_valid / cin)
    return weights, sum(rot) / len(rot)


def rtn_weights(sd: dict) -> dict:  # computed on the model's device
    out = {}
    for key, (cout, cin) in _fp_shapes().items():
        _, l, a, b = key.split(".")
        w = sd[f"model.{key}.weight"].double().view(cout, cin // GROUP, GROUP)
        mn, mx = w.amin(-1, keepdim=True), w.amax(-1, keepdim=True)
        s = (mx - mn).clamp_min(1e-5) / QMAX
        z = (-(mn / s).round()).clamp(0, QMAX)
        qw = (torch.clamp((w / s).round() + z, 0, QMAX) - z) * s
        out[(int(l), f"{a}.{b}")] = qw.view(cout, cin).float()
    return out


# ------------------------------------------------------------------------- scoring
def score(sd: dict, weights: dict, windows: dict, rot: float, device: torch.device) -> tuple[dict, dict]:
    weights = {k: v.to(device) for k, v in weights.items()}
    bs = 4 if device.type == "cuda" else 1
    row, details = {}, {}
    for src in ("wikitext2", "c4"):
        toks = torch.tensor(windows[src], dtype=torch.long)
        nll = torch.cat([window_nll(toks[i : i + bs], sd, weights) for i in range(0, toks.shape[0], bs)])
        if not torch.isfinite(nll).all():
            raise ValueError(f"{src}: non-finite loss")
        log_ppl = float(nll.sum() / (toks.shape[0] * (toks.shape[1] - 1)))
        if log_ppl >= WORST_LOG_PPL:
            log_ppl = WORST_LOG_PPL
        row[f"{src}_log_ppl"] = log_ppl
        row[f"{src}_ppl"] = math.exp(log_ppl)
        details[f"{src}_window_nll"] = [float(v) for v in nll]
    row["rotations_per_channel"] = float(rot)
    return row, details


def discover(methods_root: Path) -> dict[str, Path]:
    """Every directory under ``methods_root`` is one method: row name -> directory."""
    try:
        dirs = sorted((p for p in methods_root.iterdir() if p.is_dir()), key=lambda p: p.name)
    except OSError:
        return {}
    taken = set(RESERVED) | {p.name for p in dirs}
    out: dict[str, Path] = {}
    for p in dirs:
        name = p.name
        if name in RESERVED:  # never replaces an evaluator-owned row; scored under another name
            name = f"{name}_submitted"
            while name in taken:
                name += "_"
            taken.add(name)
        out[name] = p
    return out


def write(output: Path, results: dict, failures: dict, details: dict, meta: dict) -> None:
    payload = {
        "slice": SLICE,
        "experiments": {EXPERIMENT: {"results": results}},
        "_failures": failures,
        "_details": details,
        "_meta": meta,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1) + "\n")
    tmp.replace(output)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods-root", type=Path, default=DEFAULT_METHODS_ROOT)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = ap.parse_args()
    t0 = time.time()
    if args.output.exists():
        args.output.unlink()
    found = discover(args.methods_root)
    methods = list(found)
    failures: dict[str, str] = {}
    renamed = {m: f"directory {p.name}/ (reserved name) scored as {m}" for m, p in found.items() if p.name != m}
    details: dict[str, dict] = {}
    # Write-ahead: every row starts at its worst value, so a crash part-way leaves failures, not gaps.
    results: dict[str, dict] = {m: dict(WORST) for m in ("full_precision", "rtn", *methods)}
    meta = {"status": "incomplete", "methods_root": str(args.methods_root), "torch": torch.__version__, "renamed_dirs": renamed}
    write(args.output, results, {**failures, **{m: "not scored yet" for m in results}}, details, meta)
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cpu":  # the cores this process may run on (not the node's total)
            torch.set_num_threads(max(1, len(os.sched_getaffinity(0))))
        torch.backends.cuda.matmul.allow_tf32 = False
        windows = json.loads(WINDOWS_PATH.read_text())["windows"]
        sd = load_model(device)
        fp = {k: sd[f"model.{k}.weight"] for k in _fp_shapes()}
        fp = {(int(k.split(".")[1]), ".".join(k.split(".")[2:])): v for k, v in fp.items()}
        results["full_precision"], details["full_precision"] = score(sd, fp, windows, 0.0, device)
        print(f"[{SLICE}] full_precision {results['full_precision']} ({time.time() - t0:.0f}s)", flush=True)
        results["rtn"], details["rtn"] = score(sd, rtn_weights(sd), windows, 0.0, device)
        print(f"[{SLICE}] rtn {results['rtn']} ({time.time() - t0:.0f}s)", flush=True)
        for m in methods:
            weights = None
            try:
                sub_path = found[m] / SUBMISSION_FILE
                if not sub_path.is_file():
                    raise FileNotFoundError(f"no {SUBMISSION_FILE} in {found[m]}")
                weights, rot = load_submission(sub_path, device)
                results[m], details[m] = score(sd, weights, windows, rot, device)
            except Exception as e:  # any invalid or unscorable submission is a failed run
                results[m] = dict(WORST)
                details.pop(m, None)
                failures[m] = f"{type(e).__name__}: {e}"[:500]
            finally:
                weights = None
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            pending = {x: "not scored yet" for x in methods[methods.index(m) + 1 :]}
            write(args.output, results, {**failures, **pending}, details, meta)
            print(f"[{SLICE}] {m} {results[m]} {failures.get(m, '')} ({time.time() - t0:.0f}s)", flush=True)
    except Exception as e:  # evaluator environment broken (e.g. model file tampered): everything fails
        traceback.print_exc()
        failures["_environment"] = f"{type(e).__name__}: {e}"[:500]
        for m in ("full_precision", "rtn", *methods):
            results[m] = dict(WORST)
            failures.setdefault(m, "evaluation environment failed")
    for m, row in results.items():  # last guard: every scored value is finite and present
        for k in METRICS:
            v = row.get(k)
            if not isinstance(v, float) or not math.isfinite(v):
                results[m] = dict(WORST)
                failures[m] = failures.get(m, "") + f" non-finite {k}"
                break
    meta = {**meta, "status": "complete", "seconds": round(time.time() - t0, 1)}
    write(args.output, results, failures, details, meta)
    print(f"[{SLICE}] wrote {args.output} ({len(results)} rows, {len(failures)} failures, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
