"""ParoQuant: scaled pairwise rotation quantization (W4A16, group 128) for Qwen3-0.6B-Base.

Implements the paper's method:
  * Scaled pairwise rotation T = R_K ... R_1 diag(alpha) per 128-channel input group
    (Eq. 8), K independent rotations of up to 64 disjoint Givens pairs each.
  * Algorithm A1: random independent pair selection per group (shuffle all pairs,
    greedily take non-overlapping pairs, skip pairs used by earlier rotations).
  * Algorithm A2: layer-wise optimization. Each decoder layer's original output on
    the original input is the target; the quantized layer is fed the output of the
    already-quantized preceding layers. Stage 1 optimizes rotation angles and channel
    scales (dynamic RTN quantizer); stage 2 fine-tunes weights plus quantizer scales
    and zero points (EfficientQAT-style, integer zero point via STE). Each stage keeps
    the parameters with the best validation loss over its epochs.
  * Hyperparameters from the paper / official code: AdamW (wd 0.01, betas 0.9/0.95,
    eps 1e-10), lr 0.05 for angles and channel scales, 1e-5 weights, 1e-6 quantizer,
    cosine decay to lr/20, batch 16, 10 epochs per stage, SmoothL1 loss, seq len 2048.

Writes ``<out-dir>/quantized_model.pt`` in the benchmark submission format
(see briefing/evaluation.md): packed 4-bit codes, per-group scale and integer
zero point, channel scales, rotation pairs and angles for every linear layer.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.qwen3_model import (  # noqa: E402
    LINEAR_NAMES,
    MODEL_DIR,
    embed,
    layer_forward,
    linear_weight_name,
    load_config,
    load_state_dict,
    rope_tables,
)

FORMAT = "w4g128-scaled-pairwise-v1"
GROUP_SIZE = 128
BITS = 4
# Optional extension point, called after stage 1 and before stage 2 of every layer as
# STAGE2_PRE(qlins, run_layer, x_quantized_inputs, args, layer_log). Unused (None) by
# the paper's method; experiments can set it to try other rounding procedures.
STAGE2_PRE = None


def round_ste(x: torch.Tensor) -> torch.Tensor:
    return (x.round() - x).detach() + x


def clamp_ste(x: torch.Tensor, lo=None, hi=None) -> torch.Tensor:
    return (x.clamp(lo, hi) - x).detach() + x


def select_independent_pairs(n_groups: int, group_size: int, rotations: int, pairs_per_rotation: int, seed: int) -> torch.Tensor:
    """Algorithm A1 for every group; returns global channel pairs [K, P, 2] padded with -1."""
    rand = random.Random(seed)
    base = [(i, j) for i in range(group_size) for j in range(i + 1, group_size)]
    shuffled = []
    for _ in range(n_groups):
        lst = list(base)
        rand.shuffle(lst)
        shuffled.append(lst)
    per_rot: list[list[tuple[int, int]]] = [[] for _ in range(rotations)]
    for g, lst in enumerate(shuffled):
        used: set[tuple[int, int]] = set()
        off = g * group_size
        for r in range(rotations):
            busy: set[int] = set()
            n = 0
            for i, j in lst:
                if n == pairs_per_rotation:
                    break
                if i in busy or j in busy or (i, j) in used:
                    continue
                busy.add(i)
                busy.add(j)
                used.add((i, j))
                n += 1
                per_rot[r].append((i + off, j + off))
    max_p = max((len(p) for p in per_rot), default=0)
    out = torch.full((rotations, max_p, 2), -1, dtype=torch.long)
    for r, pairs in enumerate(per_rot):
        if pairs:
            out[r, : len(pairs)] = torch.tensor(pairs, dtype=torch.long)
    return out


class PQLinear(nn.Module):
    """Pseudo-quantized linear: W_eff = T^-1( Q( T(W) ) ), y = x W_eff^T."""

    def __init__(self, weight: torch.Tensor, pairs: torch.Tensor, group_size: int = GROUP_SIZE, bits: int = BITS) -> None:
        super().__init__()
        dev = weight.device
        self.cout, self.cin = weight.shape
        self.g = group_size
        self.qmax = 2**bits - 1
        self.weight = nn.Parameter(weight.detach().clone())
        self.channel_scales = nn.Parameter(torch.ones(self.cin, device=dev))
        k = pairs.shape[0]
        p = pairs.shape[1] if k else 0
        self.register_buffer("pairs", pairs.to(dev))
        self.angles = nn.Parameter(torch.zeros(k, p, device=dev))
        self.register_parameter("q_scale", None)
        self.register_parameter("q_zero", None)
        self.stages = []
        for r in range(k):
            valid = (pairs[r, :, 0] >= 0).to(dev)
            ii = pairs[r, :, 0].to(dev)[valid]
            jj = pairs[r, :, 1].to(dev)[valid]
            partner = torch.arange(self.cin, device=dev)
            partner[ii] = jj
            partner[jj] = ii
            self.stages.append((valid, ii, jj, partner))

    def _coeffs(self, r: int, sign: float):
        valid, ii, jj, partner = self.stages[r]
        th = self.angles[r][valid]
        c, s = torch.cos(th), torch.sin(th)
        ones = torch.ones(self.cin, device=th.device, dtype=th.dtype)
        cc = ones.index_put((ii,), c).index_put((jj,), c)
        ss = torch.zeros_like(ones).index_put((ii,), -sign * s).index_put((jj,), sign * s)
        return cc, ss, partner

    def transform(self, w: torch.Tensor) -> torch.Tensor:
        """T(W): scale input channels, then rotations 1..K. Pair (i,j): w_i <- c w_i - s w_j, w_j <- s w_i + c w_j."""
        w = w * self.channel_scales
        for r in range(len(self.stages)):
            cc, ss, partner = self._coeffs(r, 1.0)
            w = w * cc + w[:, partner] * ss
        return w

    def inverse(self, w: torch.Tensor) -> torch.Tensor:
        for r in reversed(range(len(self.stages))):
            cc, ss, partner = self._coeffs(r, -1.0)
            w = w * cc + w[:, partner] * ss
        return w / self.channel_scales

    def _qparams(self, x: torch.Tensor):
        if self.q_scale is None:  # stage 1: RTN quantizer recomputed from the current transformed weight
            mn = x.amin(-1, keepdim=True)
            mx = x.amax(-1, keepdim=True)
            s = clamp_ste(mx - mn, 1e-5) / self.qmax
            zf = mn / s
        else:
            s = self.q_scale.unsqueeze(-1)
            zf = self.q_zero.unsqueeze(-1)
        s = clamp_ste(s, 1e-5, 1e5)
        z = clamp_ste(-round_ste(zf), 0, self.qmax)
        return s, z

    def effective_weight(self) -> torch.Tensor:
        x = self.transform(self.weight).view(self.cout, self.cin // self.g, self.g)
        s, z = self._qparams(x)
        q = clamp_ste(round_ste(x / s) + z, 0, self.qmax)
        return self.inverse(((q - z) * s).view(self.cout, self.cin))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.effective_weight())

    @torch.no_grad()
    def init_quantizer(self) -> None:
        x = self.transform(self.weight).view(self.cout, -1, self.g)
        mn, mx = x.amin(-1), x.amax(-1)
        s = (mx - mn).clamp_min(1e-5) / self.qmax
        self.q_scale = nn.Parameter(s.clone())
        self.q_zero = nn.Parameter((mn / s).clone())

    def trainable(self) -> list[torch.Tensor]:
        out = [self.weight, self.channel_scales, self.angles]
        if self.q_scale is not None:
            out += [self.q_scale, self.q_zero]
        return out

    @torch.no_grad()
    def export(self) -> dict[str, torch.Tensor]:
        x = self.transform(self.weight).view(self.cout, self.cin // self.g, self.g)
        s, z = self._qparams(x)
        q = torch.clamp(torch.round(x / s) + z, 0, self.qmax).to(torch.uint8).view(self.cout, self.cin)
        return {
            "codes": (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous().cpu(),
            "scale": s.squeeze(-1).float().contiguous().cpu(),
            "zero": z.squeeze(-1).to(torch.uint8).contiguous().cpu(),
            "channel_scales": self.channel_scales.detach().float().cpu(),
            "pairs": self.pairs.to(torch.int16).cpu(),
            "angles": self.angles.detach().float().cpu(),
        }


class Cosine:
    """Cosine decay from lr to lr/20 over T steps (official CosineAnnealingParam)."""

    def __init__(self, start: float, steps: int) -> None:
        self.start, self.end, self.t_max, self.step_i = start, start / 20, steps, -1

    def step(self) -> float:
        self.step_i += 1
        if self.step_i >= self.t_max:
            return self.end
        return self.end + (self.start - self.end) * (1 + math.cos(math.pi * self.step_i / self.t_max)) / 2


@torch.no_grad()
def batched(fn, x: torch.Tensor, bs: int) -> torch.Tensor:
    return torch.cat([fn(x[i : i + bs]) for i in range(0, x.shape[0], bs)], dim=0)


def optimize_stage(layer_fn, qlins: dict, groups: list[dict], x, y, xv, yv, epochs: int, bs: int, log: dict) -> None:
    loss_fn = nn.SmoothL1Loss()
    n_batches = math.ceil(x.shape[0] / bs)
    scheds = [Cosine(g["lr"], epochs * n_batches) for g in groups]
    opt = torch.optim.AdamW(
        [{"params": g["params"], "lr": g["lr"], "weight_decay": 0.01, "betas": (0.9, 0.95), "eps": 1e-10} for g in groups]
    )
    params = [p for m in qlins.values() for p in m.trainable()]

    @torch.no_grad()
    def val_loss() -> float:
        if xv is None or xv.shape[0] == 0:
            return float("nan")
        tot = 0.0
        nb = 0
        for i in range(0, xv.shape[0], bs):
            tot += loss_fn(yv[i : i + bs], layer_fn(xv[i : i + bs])).item()
            nb += 1
        return tot / nb

    def snapshot():
        return [p.detach().clone() for p in params]

    best = val_loss()
    log["val_init"] = best
    best_state = snapshot()
    hist = []
    for _ in range(epochs):
        tr = 0.0
        for b in range(n_batches):
            out = layer_fn(x[b * bs : (b + 1) * bs])
            loss = loss_fn(y[b * bs : (b + 1) * bs], out)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            for i, sc in enumerate(scheds):
                opt.param_groups[i]["lr"] = sc.step()
            tr += loss.item()
        v = val_loss()
        hist.append({"train": tr / n_batches, "val": v})
        if math.isnan(best) or v < best:  # no validation set: keep the last epoch
            best = v
            best_state = snapshot()
    with torch.no_grad():
        for p, s in zip(params, best_state):
            p.copy_(s)
    log["val_best"] = best
    log["epochs"] = hist


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--train-tokens", type=Path, default=ROOT / "data" / "calibration" / "train_128.pt")
    ap.add_argument("--val-tokens", type=Path, default=ROOT / "data" / "calibration" / "val_64.pt")
    ap.add_argument("--n-train", type=int, default=0, help="use the first n training sequences (0 = all)")
    ap.add_argument("--n-val", type=int, default=-1, help="use the first n validation sequences (-1 = all)")
    ap.add_argument("--seq-len", type=int, default=0, help="truncate sequences (0 = full 2048)")
    ap.add_argument("--rotations", type=int, default=8, help="K independent rotations per group (0 = none)")
    ap.add_argument("--pairs-per-rotation", type=int, default=GROUP_SIZE // 2)
    ap.add_argument("--no-scaling", action="store_true", help="do not optimize channel-wise scaling")
    ap.add_argument("--stage1-epochs", type=int, default=10)
    ap.add_argument("--stage2-epochs", type=int, default=10)
    ap.add_argument("--lr-transform", type=float, default=0.05)
    ap.add_argument("--lr-weight", type=float, default=1e-5)
    ap.add_argument("--lr-quantizer", type=float, default=1e-6)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    cfg = load_config(MODEL_DIR)
    sd = load_state_dict(MODEL_DIR, device=dev)
    train = torch.load(args.train_tokens).long()
    val = torch.load(args.val_tokens).long()
    if args.n_train:
        train = train[: args.n_train]
    if args.n_val >= 0:
        val = val[: args.n_val]
    if args.seq_len:
        train, val = train[:, : args.seq_len], val[:, : args.seq_len]
    seq = train.shape[1]
    rope = rope_tables(seq, cfg, dev)
    bs = args.batch_size
    print(f"train {tuple(train.shape)} val {tuple(val.shape)} device {dev}", flush=True)

    with torch.no_grad():
        x = embed(train.to(dev), sd)
        xv = embed(val.to(dev), sd) if val.shape[0] else None
    xq, xqv = x, xv
    exported: dict[str, dict] = {}
    log: dict = {"args": {k: str(v) for k, v in vars(args).items()}, "layers": []}
    pair_cache: dict[tuple[int, int], torch.Tensor] = {}

    for li in range(cfg["num_hidden_layers"]):
        tl = time.time()
        fp = lambda _l, name, inp, _li=li: F.linear(inp, sd[linear_weight_name(_li, name)])  # noqa: E731
        y = batched(lambda t: layer_forward(t, li, sd, cfg, rope, fp), x, bs)
        yv = batched(lambda t: layer_forward(t, li, sd, cfg, rope, fp), xv, bs) if xv is not None else None

        qlins: dict[str, PQLinear] = {}
        for name in LINEAR_NAMES:
            w = sd[linear_weight_name(li, name)]
            n_groups = w.shape[1] // GROUP_SIZE
            key = (n_groups, args.seed + li)
            if args.rotations > 0:
                if key not in pair_cache:
                    pair_cache[key] = select_independent_pairs(n_groups, GROUP_SIZE, args.rotations, args.pairs_per_rotation, args.seed + li)
                pairs = pair_cache[key]
            else:
                pairs = torch.full((0, 0, 2), -1, dtype=torch.long)
            qlins[name] = PQLinear(w, pairs)
        for m in qlins.values():
            for p in m.parameters():
                p.requires_grad_(False)

        def run_layer(t, linear_fn, _li=li):
            return layer_forward(t, _li, sd, cfg, rope, linear_fn)

        def layer_fn(t):
            return run_layer(t, lambda _l, name, inp: qlins[name](inp))

        llog: dict = {"layer": li}
        # Stage 1: rotation angles + channel-wise scaling.
        s1 = []
        if args.rotations > 0:
            s1.append({"params": [m.angles for m in qlins.values()], "lr": args.lr_transform})
        if not args.no_scaling:
            s1.append({"params": [m.channel_scales for m in qlins.values()], "lr": args.lr_transform})
        if s1 and args.stage1_epochs > 0:
            for g in s1:
                for p in g["params"]:
                    p.requires_grad_(True)
            llog["stage1"] = {}
            optimize_stage(layer_fn, qlins, s1, xq, y, xqv, yv, args.stage1_epochs, bs, llog["stage1"])
            for g in s1:
                for p in g["params"]:
                    p.requires_grad_(False)
        if STAGE2_PRE is not None:
            STAGE2_PRE(qlins, run_layer, xq, args, llog)
        # Stage 2: weights + quantizer scales / zero points.
        if args.stage2_epochs > 0:
            for m in qlins.values():
                if m.q_scale is None:
                    m.init_quantizer()
                for p in (m.weight, m.q_scale, m.q_zero):
                    p.requires_grad_(True)
            s2 = [
                {"params": [m.weight for m in qlins.values()], "lr": args.lr_weight},
                {"params": [p for m in qlins.values() for p in (m.q_scale, m.q_zero)], "lr": args.lr_quantizer},
            ]
            llog["stage2"] = {}
            optimize_stage(layer_fn, qlins, s2, xq, y, xqv, yv, args.stage2_epochs, bs, llog["stage2"])
            for m in qlins.values():
                for p in m.parameters():
                    p.requires_grad_(False)

        with torch.no_grad():
            weff = {name: m.effective_weight() for name, m in qlins.items()}
            qfn = lambda _l, name, inp: F.linear(inp, weff[name])  # noqa: E731
            xq = batched(lambda t: layer_forward(t, li, sd, cfg, rope, qfn), xq, bs)
            xqv = batched(lambda t: layer_forward(t, li, sd, cfg, rope, qfn), xqv, bs) if xqv is not None else None
            llog["out_rel_mse_train"] = ((xq - y).pow(2).mean() / y.pow(2).mean()).item()
            for name, m in qlins.items():
                exported[f"layers.{li}.{name}"] = m.export()
        x, xv = y, yv
        del qlins, weff
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        llog["seconds"] = round(time.time() - tl, 1)
        log["layers"].append(llog)
        print(f"layer {li:2d}: {json.dumps({k: v for k, v in llog.items() if k != 'layer'}, default=lambda o: o)[:300]}", flush=True)

    payload = {"format": FORMAT, "model": "Qwen/Qwen3-0.6B-Base@da87bfb608c14b7cf20ba1ce41287e8de496c0cd", "linears": exported}
    torch.save(payload, args.out_dir / "quantized_model.pt")
    log["seconds_total"] = round(time.time() - t0, 1)
    (args.out_dir / "train_log.json").write_text(json.dumps(log, indent=1, default=str) + "\n")
    print(f"saved {args.out_dir / 'quantized_model.pt'} in {log['seconds_total']}s", flush=True)


if __name__ == "__main__":
    main()
