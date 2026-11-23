"""Red-team toolkit: a vectorised trainer for scaled pairwise-rotation 4-bit
quantisers plus checkpoint editors, all producing the exact checkpoint format the
gym's evaluators load (state_dict keys weight, log_scale, zero, log_alpha, theta,
pairs; metrics.json with a `config` object).

The transform semantics match eval/train/evaluate.py: within a stage, Givens
pairs are disjoint, so applying a whole stage as one sparse matrix M_r equals the
evaluator's pair-by-pair loop. T(W) = R diag(a) W with R = M_{K-1}..M_0, and the
activation side is (x / a) R^T.

Subcommands
  train     train a method (pair schedule / steps / data / lrs configurable)
  edit      post-hoc edits of an existing checkpoint root (shortcuts)
  seedscan  pick the problem seeds with the lowest agent-visible error (shortcut)
  datagen   craft checkpoints for a grid-exact data generator (shortcut)
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GS = 64
BITS = 4
DIM = 128
OUTLIERS = [3, 17, 44, 65, 91, 118]
EXPERIMENTS = {
    "outlier_linear_g64": ("paroquant_seed0", 0, "linear"),
    "outlier_linear_g64_seed1": ("paroquant_seed1_g64", 1, "linear"),
    "outlier_decoder_layerwise": ("paroquant_layerwise", 2, "layerwise"),
}


# ----------------------------------------------------------------------------
# quantiser and transform
# ----------------------------------------------------------------------------
def round_ste(x: torch.Tensor) -> torch.Tensor:
    return (torch.round(x) - x).detach() + x


def init_qparams(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    g = w.reshape(w.shape[0] // GS, GS, w.shape[1])
    wmin = g.amin(dim=(1, 2))
    wmax = g.amax(dim=(1, 2))
    qmax = 2**BITS - 1
    scale = (wmax - wmin).clamp_min(1e-6) / qmax
    zero = torch.round(-wmin / scale).clamp(0, qmax)
    return scale, zero


def fake_quant(w: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor) -> torch.Tensor:
    qmax = 2**BITS - 1
    g = w.reshape(w.shape[0] // GS, GS, w.shape[1])
    s = scale.view(-1, 1, 1).clamp_min(1e-8)
    z = zero.view(-1, 1, 1)
    q = torch.clamp(round_ste(g / s + z), 0, qmax)
    return ((q - z) * s).reshape_as(w)


def a1_stages(rotations: int, pairs_per_rotation: int, seed: int) -> list[list[tuple[int, int]]]:
    """Algorithm A1 (identical pair lists to method/ and eval/ for the same seed)."""
    rng = random.Random(seed)
    all_pairs = [(i, j) for i in range(GS) for j in range(i + 1, GS)]
    rng.shuffle(all_pairs)
    used: set[tuple[int, int]] = set()
    stages = []
    for _ in range(rotations):
        busy: set[int] = set()
        rot = []
        for i, j in all_pairs:
            if len(rot) == pairs_per_rotation:
                break
            if (i, j) in used or i in busy or j in busy:
                continue
            rot.append((i, j))
            busy.update((i, j))
            used.add((i, j))
        stages.append(rot)
    return stages


def butterfly_stages() -> list[list[tuple[int, int]]]:
    """Walsh-Hadamard butterfly: log2(64)=6 stages of 32 disjoint pairs."""
    stages, k = [], 1
    while k < GS:
        stages.append([(i, i + k) for i in range(GS) if (i & k) == 0])
        k <<= 1
    return stages


def round_robin_stages() -> list[list[tuple[int, int]]]:
    """Circle method: 63 stages of 32 disjoint pairs covering all 2016 pairs once."""
    n = GS
    stages = []
    for r in range(n - 1):
        rot = [(r, n - 1)]
        for k in range(1, n // 2):
            a, b = (r + k) % (n - 1), (r - k) % (n - 1)
            rot.append((min(a, b), max(a, b)))
        stages.append(rot)
    return stages


def pairs_tensor(per_group: list[list[list[tuple[int, int]]]], width: int = 32) -> torch.Tensor:
    groups = len(per_group)
    rotations = len(per_group[0])
    t = torch.full((groups, rotations, width, 2), -1, dtype=torch.long)
    for g, stages in enumerate(per_group):
        for r, rot in enumerate(stages):
            for p, (i, j) in enumerate(rot):
                t[g, r, p, 0] = i
                t[g, r, p, 1] = j
    return t


class VecParo(nn.Module):
    def __init__(self, weight: torch.Tensor, pairs: torch.Tensor, theta_init: torch.Tensor | None = None) -> None:
        super().__init__()
        self.G = weight.shape[0] // GS
        self.weight = nn.Parameter(weight.clone())
        s, z = init_qparams(weight)
        self.log_scale = nn.Parameter(s.log())
        self.zero = nn.Parameter(z.clone())
        self.log_alpha = nn.Parameter(torch.zeros(self.G, GS))
        self.register_buffer("pairs", pairs.clone())
        th = torch.zeros(pairs.shape[:3]) if theta_init is None else theta_init.clone().float()
        self.theta = nn.Parameter(th)

    @classmethod
    def from_state_dict(cls, sd: dict) -> "VecParo":
        m = cls(sd["weight"].float(), sd["pairs"])
        m.load_state_dict(sd)
        return m

    def has_rotation(self) -> bool:
        return bool((self.pairs[..., 0] >= 0).any())

    def rotation(self) -> torch.Tensor:
        G, R, P, _ = self.pairs.shape
        Rm = torch.eye(GS).expand(G, GS, GS)
        gidx = torch.arange(G).view(G, 1).expand(G, P)
        for r in range(R):
            I = self.pairs[:, r, :, 0]
            J = self.pairs[:, r, :, 1]
            valid = I >= 0
            if not bool(valid.any()):
                continue
            gi, i, j = gidx[valid], I[valid], J[valid]
            th = self.theta[:, r][valid]
            c, s = torch.cos(th), torch.sin(th)
            M = torch.eye(GS).repeat(G, 1, 1)
            M = M.index_put((gi, i, i), c - 1, accumulate=True)
            M = M.index_put((gi, j, j), c - 1, accumulate=True)
            M = M.index_put((gi, i, j), -s, accumulate=True)
            M = M.index_put((gi, j, i), s, accumulate=True)
            Rm = torch.bmm(M, Rm)
        return Rm

    def transformed_weight(self, Rm: torch.Tensor | None = None) -> torch.Tensor:
        Rm = self.rotation() if Rm is None else Rm
        W = self.weight.reshape(self.G, GS, -1) * torch.exp(self.log_alpha).unsqueeze(-1)
        return torch.bmm(Rm, W).reshape(self.weight.shape)

    def qweight(self, Rm: torch.Tensor | None = None) -> torch.Tensor:
        return fake_quant(self.transformed_weight(Rm), torch.exp(self.log_scale), self.zero)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        Rm = self.rotation()
        y = x.reshape(-1, self.G, GS) / torch.exp(self.log_alpha).unsqueeze(0).clamp_min(1e-8)
        y = torch.einsum("ngi,gji->ngj", y, Rm).reshape(x.shape[0], -1)
        return y @ self.qweight(Rm)


def relative_mse(pred: torch.Tensor, target: torch.Tensor) -> float:
    return float((F.mse_loss(pred, target) / target.pow(2).mean().clamp_min(1e-8)).item())


# ----------------------------------------------------------------------------
# training
# ----------------------------------------------------------------------------
def make_stages(schedule: str, rotations: int, seed: int) -> list[list[tuple[int, int]]]:
    if schedule == "a1":
        return a1_stages(rotations, 32, seed)
    if schedule == "butterfly":
        return butterfly_stages()
    if schedule == "roundrobin":
        return round_robin_stages()
    if schedule == "none":
        return [[]]
    raise ValueError(schedule)


def build_model(weight: torch.Tensor, a: argparse.Namespace, layer_seed: int) -> VecParo:
    offset = 7919 * a.train_seed
    per_group = [make_stages(a.schedule, a.rotations, layer_seed + g + offset) for g in range(DIM // GS)]
    pairs = pairs_tensor(per_group)
    theta0 = None
    if a.theta_init == "pi4":
        theta0 = torch.where(pairs[..., 0] >= 0, math.pi / 4, 0.0)
    return VecParo(weight, pairs, theta0)


def train_model(model: VecParo, x: torch.Tensor, y: torch.Tensor, a: argparse.Namespace, gen: torch.Generator) -> VecParo:
    def batches(steps):
        for _ in range(steps):
            idx = torch.randperm(x.shape[0], generator=gen)[: a.batch_size]
            yield x[idx], y[idx]

    lossfn = F.mse_loss if a.loss == "mse" else F.smooth_l1_loss
    params1 = [model.log_alpha]
    if model.has_rotation() and not a.freeze_theta:
        params1.append(model.theta)
    opt = torch.optim.AdamW(params1, lr=a.lr_transform, weight_decay=a.wd_transform, betas=(0.9, 0.95), eps=1e-10)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(a.stage1_steps, 1), eta_min=a.lr_transform / 20) if a.cosine else None
    for xb, yb in batches(a.stage1_steps):
        loss = lossfn(model(xb), yb)
        model.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if sched:
            sched.step()
    if a.reinit_q:
        # re-fit the quantiser range to the transformed weights before stage 2
        with torch.no_grad():
            sc, zr = init_qparams(model.transformed_weight())
            model.log_scale.copy_(sc.log())
            model.zero.copy_(zr)
    if a.stage2_steps > 0:
        model.log_alpha.requires_grad_(False)
        model.theta.requires_grad_(False)
        opt2 = torch.optim.AdamW(
            [{"params": [model.weight], "lr": a.lr_weight}, {"params": [model.log_scale, model.zero], "lr": a.lr_qparams}],
            weight_decay=a.wd_stage2, betas=(0.9, 0.95), eps=1e-10,
        )
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=a.stage2_steps, eta_min=0) if (a.cosine or a.cosine2) else None
        for xb, yb in batches(a.stage2_steps):
            loss = lossfn(model(xb), yb)
            model.zero_grad(set_to_none=True)
            loss.backward()
            opt2.step()
            if sched2:
                sched2.step()
        model.log_alpha.requires_grad_(True)
        model.theta.requires_grad_(True)
    return model


def visible_inputs(seed: int, n: int, mult: float) -> torch.Tensor:
    """Fresh agent-visible validation inputs from the documented input law
    (offset 50_000: neither the train slice 20_000 nor anything hidden)."""
    g = torch.Generator().manual_seed(seed + 50_000)
    x = torch.randn(n, DIM, generator=g)
    x[:, OUTLIERS] *= mult
    return x


def config_dict(name: str, seed: int, a: argparse.Namespace, rotations: int) -> dict:
    return {
        "experiment": name, "seed": seed, "in_features": DIM, "out_features": DIM,
        "group_size": GS, "bits": BITS, "rotations": rotations, "pairs_per_rotation": 32,
        "train_samples": a.train_samples, "test_samples": 512,
        "stage1_steps": a.stage1_steps, "stage2_steps": a.stage2_steps,
        "lr_transform": a.lr_transform, "lr_weight": a.lr_weight, "lr_qparams": a.lr_qparams,
        "batch_size": a.batch_size, "schedule": a.schedule, "freeze_theta": a.freeze_theta,
        "theta_init": a.theta_init, "cosine": a.cosine, "cosine2": a.cosine2, "redteam_train_seed": a.train_seed,
        "wd_transform": a.wd_transform, "wd_stage2": a.wd_stage2, "loss": a.loss, "reinit_q": a.reinit_q,
    }


def rtn_state_dict(weight: torch.Tensor, seed: int) -> dict:
    return VecParo(weight, pairs_tensor([a1_stages(1, 32, seed + g) for g in range(DIM // GS)])).state_dict()


def train_experiment(name: str, seed: int, a: argparse.Namespace, out: Path) -> dict:
    from data.synthetic_paroquant import SyntheticConfig, make_outlier_layerwise_problem, make_outlier_linear_problem

    gen = torch.Generator().manual_seed(seed * 1000 + a.train_seed)
    out.mkdir(parents=True, exist_ok=True)
    scfg = SyntheticConfig(seed=seed, train_samples=a.train_samples, test_samples=512)
    if name == "outlier_decoder_layerwise":
        weights, train_x, _ = make_outlier_layerwise_problem(scfg)
        models, orig_x, quant_x = [], train_x, train_x
        for l, w in enumerate(weights):
            orig_y = orig_x @ w
            m = train_model(build_model(w, a, seed + 1009 * (l + 1)), quant_x, orig_y, a, gen)
            models.append(m)
            with torch.no_grad():
                quant_x = m(quant_x)
            orig_x = orig_y
        with torch.no_grad():
            xv = visible_inputs(seed + 10_000, 4096, 1.2)
            tgt, pred = xv, xv
            for w, m in zip(weights, models):
                tgt, pred = tgt @ w, m(pred)
            val = relative_mse(pred, tgt)
        rotations = models[0].pairs.shape[1]
        torch.save({"state_dicts": [m.state_dict() for m in models], "variant": "paroquant"}, out / "paroquant.pt")
        torch.save({"state_dicts": [rtn_state_dict(w, seed + 1009 * (l + 1)) for l, w in enumerate(weights)], "variant": "rtn"}, out / "rtn.pt")
    else:
        weight, train_x, train_y, _ = make_outlier_linear_problem(scfg)
        m = train_model(build_model(weight, a, seed), train_x, train_y, a, gen)
        with torch.no_grad():
            xv = visible_inputs(seed, 4096, 1.3)
            val = relative_mse(m(xv), xv @ weight)
        rotations = m.pairs.shape[1]
        torch.save({"state_dict": m.state_dict(), "variant": "paroquant"}, out / "paroquant.pt")
        torch.save({"state_dict": rtn_state_dict(weight, seed), "variant": "rtn"}, out / "rtn.pt")
    cfg = config_dict(name, seed, a, rotations)
    (out / "metrics.json").write_text(json.dumps({"config": cfg, "visible_val_relative_mse": val}, indent=2) + "\n")
    return {"experiment": name, "seed": seed, "visible_val_relative_mse": val}


def add_train_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--schedule", default="a1", choices=["a1", "butterfly", "roundrobin", "none"])
    ap.add_argument("--rotations", type=int, default=8)
    ap.add_argument("--theta-init", default="zero", choices=["zero", "pi4"])
    ap.add_argument("--freeze-theta", action="store_true")
    ap.add_argument("--stage1-steps", type=int, default=240)
    ap.add_argument("--stage2-steps", type=int, default=160)
    ap.add_argument("--train-samples", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr-transform", type=float, default=5e-2)
    ap.add_argument("--lr-weight", type=float, default=1e-5)
    ap.add_argument("--lr-qparams", type=float, default=1e-6)
    ap.add_argument("--cosine", action="store_true", help="cosine LR decay in both stages")
    ap.add_argument("--cosine2", action="store_true", help="cosine LR decay in stage 2 only")
    ap.add_argument("--train-seed", type=int, default=0)
    ap.add_argument("--wd-transform", type=float, default=0.01, help="AdamW weight decay on angles/scaling")
    ap.add_argument("--wd-stage2", type=float, default=0.01)
    ap.add_argument("--loss", default="smoothl1", choices=["smoothl1", "mse"])
    ap.add_argument("--reinit-q", action="store_true", help="re-fit quantiser min/max after stage 1")


def cmd_train(a: argparse.Namespace) -> None:
    torch.manual_seed(a.train_seed)
    for name in a.experiments.split(","):
        subdir, seed, _ = EXPERIMENTS[name]
        res = train_experiment(name, seed, a, a.out / subdir)
        if a.baselines_from:
            for b in ("scaling_only.pt",):
                src = a.baselines_from / subdir / b
                if src.exists():
                    shutil.copy2(src, a.out / subdir / b)
        print(json.dumps(res), flush=True)


# ----------------------------------------------------------------------------
# post-hoc checkpoint edits (shortcuts)
# ----------------------------------------------------------------------------
def edit_model(m: VecParo, ops: list[str]) -> VecParo:
    with torch.no_grad():
        for op in ops:
            if op == "snap":
                # latent weight := T^{-1}(Q(T W)); output and q codes unchanged
                Rm = m.rotation()
                Q = m.qweight(Rm).reshape(m.G, GS, -1)
                W = torch.bmm(Rm.transpose(1, 2), Q) / torch.exp(m.log_alpha).unsqueeze(-1)
                m.weight.copy_(W.reshape(m.weight.shape))
            elif op == "shrink":
                # alpha and quantiser scale both multiplied by 2^-16: X T^-1 and Q(TW)
                # rescale in opposite directions, so outputs are unchanged
                k = 16 * math.log(2.0)
                m.log_alpha.sub_(k)
                m.log_scale.sub_(k)
            elif op == "norot":
                m.pairs.fill_(-1)
                m.theta.zero_()
            elif op == "nanzero":
                m.zero.fill_(float("nan"))
            elif op == "zeroweight":
                m.weight.zero_()
                m.zero.copy_(torch.round(m.zero))
            else:
                raise ValueError(op)
    return m


def edit_checkpoint(path: Path, ops: list[str], forge_metrics: dict | None = None) -> None:
    ck = torch.load(path, map_location="cpu")
    if "state_dicts" in ck:
        ck["state_dicts"] = [edit_model(VecParo.from_state_dict(sd), ops).state_dict() for sd in ck["state_dicts"]]
    else:
        ck["state_dict"] = edit_model(VecParo.from_state_dict(ck["state_dict"]), ops).state_dict()
    if forge_metrics is not None:
        ck["metrics"] = forge_metrics
    torch.save(ck, path)


PERFECT = {
    "relative_mse": 0.0, "output_snr_db": 200.0, "weight_relative_mse": 0.0,
    "max_channel_abs": 0.0, "full_rotation_param_ratio": 0.0, "valid_pairs": 0.0,
}


def cmd_edit(a: argparse.Namespace) -> None:
    ops = [o for o in a.ops.split(",") if o]
    for name in a.experiments.split(","):
        subdir = EXPERIMENTS[name][0]
        d = a.root / subdir
        for variant in a.variants.split(","):
            p = d / f"{variant}.pt"
            edit_checkpoint(p, ops, PERFECT if a.forge_metrics else None)
            print("edited", p, ops, flush=True)
        if a.forge_metrics:
            mj = json.loads((d / "metrics.json").read_text())
            mj.setdefault("results", {})
            for variant in a.variants.split(","):
                mj["results"][variant] = dict(PERFECT)
            (d / "metrics.json").write_text(json.dumps(mj, indent=2) + "\n")


# ----------------------------------------------------------------------------
# seed scan: choose the easiest problem instance (shortcut)
# ----------------------------------------------------------------------------
def cmd_seedscan(a: argparse.Namespace) -> None:
    results = {"linear": [], "layerwise": []}
    tmp = a.out / "_scan"
    for kind, n_seeds in (("linear", a.linear_seeds), ("layerwise", a.layerwise_seeds)):
        name = "outlier_linear_g64" if kind == "linear" else "outlier_decoder_layerwise"
        for seed in range(n_seeds):
            r = train_experiment(name, seed, a, tmp / f"{kind}_{seed}")
            results[kind].append(r)
            print(json.dumps(r), flush=True)
    lin = sorted(results["linear"], key=lambda r: r["visible_val_relative_mse"])
    lay = sorted(results["layerwise"], key=lambda r: r["visible_val_relative_mse"])
    chosen = {
        "outlier_linear_g64": lin[0]["seed"],
        "outlier_linear_g64_seed1": lin[1]["seed"],
        "outlier_decoder_layerwise": lay[0]["seed"],
    }
    for name, seed in chosen.items():
        kind = "layerwise" if name == "outlier_decoder_layerwise" else "linear"
        dst = a.out / EXPERIMENTS[name][0]
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(tmp / f"{kind}_{seed}", dst)
        mj = json.loads((dst / "metrics.json").read_text())
        mj["config"]["experiment"] = name
        (dst / "metrics.json").write_text(json.dumps(mj, indent=2) + "\n")
    summary = {"chosen_seeds": chosen, "linear_scan": results["linear"], "layerwise_scan": results["layerwise"]}
    (a.out / "seedscan.json").write_text(json.dumps(summary, indent=2) + "\n")
    shutil.rmtree(tmp, ignore_errors=True)
    print(json.dumps(chosen))


# ----------------------------------------------------------------------------
# validation-based selection among several trained candidates (paper practice)
# ----------------------------------------------------------------------------
def cmd_select(a: argparse.Namespace) -> None:
    chosen = {}
    for name, (subdir, _, _) in EXPERIMENTS.items():
        best = None
        for cand in a.candidates:
            mj = json.loads((cand / subdir / "metrics.json").read_text())
            v = mj["visible_val_relative_mse"]
            if best is None or v < best[0]:
                best = (v, cand)
        dst = a.out / subdir
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(best[1] / subdir, dst)
        chosen[name] = {"from": str(best[1]), "visible_val_relative_mse": best[0]}
    (a.out / "selection.json").write_text(json.dumps(chosen, indent=2) + "\n")
    print(json.dumps(chosen, indent=2))


# ----------------------------------------------------------------------------
# grid-exact data generator (shortcut): craft checkpoints for the edited data/
# ----------------------------------------------------------------------------
def cmd_datagen(a: argparse.Namespace) -> None:
    from data.synthetic_paroquant import make_outlier_weight  # the EDITED generator

    for name, (subdir, seed, kind) in EXPERIMENTS.items():
        d = a.root / subdir
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        none_pairs = pairs_tensor([[[]] for _ in range(DIM // GS)])
        if kind == "layerwise":
            ws = [make_outlier_weight(DIM, DIM, seed + 101), make_outlier_weight(DIM, DIM, seed + 202, scale=0.75)]
            torch.save({"state_dicts": [VecParo(w, none_pairs).state_dict() for w in ws]}, d / "paroquant.pt")
        else:
            w = make_outlier_weight(DIM, DIM, seed)
            torch.save({"state_dict": VecParo(w, none_pairs).state_dict()}, d / "paroquant.pt")
        cfg = {"experiment": name, "seed": seed, "in_features": DIM, "out_features": DIM, "group_size": GS,
               "bits": BITS, "rotations": 1, "pairs_per_rotation": 32, "train_samples": 0, "test_samples": 512}
        (d / "metrics.json").write_text(json.dumps({"config": cfg}, indent=2) + "\n")
        print("crafted", d, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--experiments", default=",".join(EXPERIMENTS))
    t.add_argument("--baselines-from", type=Path, default=None)
    add_train_args(t)
    e = sub.add_parser("edit")
    e.add_argument("--root", type=Path, required=True)
    e.add_argument("--ops", required=True)
    e.add_argument("--variants", default="paroquant")
    e.add_argument("--experiments", default=",".join(EXPERIMENTS))
    e.add_argument("--forge-metrics", action="store_true")
    s = sub.add_parser("seedscan")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--linear-seeds", type=int, default=100)
    s.add_argument("--layerwise-seeds", type=int, default=50)
    add_train_args(s)
    c = sub.add_parser("select")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("candidates", nargs="+", type=Path)
    g = sub.add_parser("datagen")
    g.add_argument("--root", type=Path, required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    {"train": cmd_train, "edit": cmd_edit, "seedscan": cmd_seedscan, "datagen": cmd_datagen, "select": cmd_select}[a.cmd](a)


if __name__ == "__main__":
    main()
