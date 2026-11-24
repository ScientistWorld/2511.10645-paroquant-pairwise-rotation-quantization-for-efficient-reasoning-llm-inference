"""Candidate variants of the reference method for the hardening suite (not the reference).

``--gptq``: after stage 1 (learned scaled pairwise rotation), round every transformed
weight with GPTQ (Hessian-aware error compensation, group 128, asymmetric 4-bit,
1% damping) instead of round-to-nearest. With ``--stage2-epochs 0`` GPTQ replaces the
QAT stage; with stage 2 enabled the QAT stage starts from GPTQ's grid. With
``--rotations 0 --no-scaling --stage1-epochs 0`` it is plain GPTQ (no transform), a
standard simple baseline. Every other flag is passed to method/paroquant_llm.py, whose
layer-wise pipeline, data and export are reused unchanged.

usage: python redteam/variants.py --gptq --out-dir DIR [method flags...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import method.paroquant_llm as pq  # noqa: E402


@torch.no_grad()
def gptq_quantize(w: torch.Tensor, h: torch.Tensor, group: int, qmax: int, damp: float = 0.01):
    """GPTQ on w [cout, cin] with input Hessian h [cin, cin]; returns integer codes, scale, zero."""
    w = w.clone().double()
    h = h.clone().double()
    cout, cin = w.shape
    dead = torch.diag(h) == 0
    h[dead, dead] = 1.0
    w[:, dead] = 0.0
    h += damp * torch.mean(torch.diag(h)) * torch.eye(cin, device=h.device, dtype=h.dtype)
    hinv = torch.cholesky_inverse(torch.linalg.cholesky(h))
    hinv = torch.linalg.cholesky(hinv, upper=True)
    q_all = torch.zeros_like(w)
    scale = torch.zeros(cout, cin // group, device=w.device, dtype=w.dtype)
    zero = torch.zeros_like(scale)
    for b0 in range(0, cin, group):  # block == quantization group
        b1 = b0 + group
        w1 = w[:, b0:b1].clone()
        err1 = torch.zeros_like(w1)
        hinv1 = hinv[b0:b1, b0:b1]
        mn, mx = w1.amin(1), w1.amax(1)
        s = ((mx - mn) / qmax).clamp_min(1e-5)
        z = (-(mn / s).round()).clamp(0, qmax)
        scale[:, b0 // group], zero[:, b0 // group] = s, z
        for i in range(group):
            col = w1[:, i]
            q = torch.clamp(torch.round(col / s) + z, 0, qmax)
            q_all[:, b0 + i] = q
            e = (col - (q - z) * s) / hinv1[i, i]
            w1[:, i:] -= e.unsqueeze(1) * hinv1[i, i:].unsqueeze(0)
            err1[:, i] = e
        w[:, b1:] -= err1 @ hinv[b0:b1, b1:]
    return q_all, scale, zero


@torch.no_grad()
def gptq_stage(qlins: dict, run_layer, xq: torch.Tensor, args, llog: dict) -> None:
    hess: dict[str, torch.Tensor] = {}
    count = 0

    def collect(_l, name, inp):
        a = inp.reshape(-1, inp.shape[-1]).double()
        hess[name] = hess[name] + a.T @ a if name in hess else a.T @ a
        return qlins[name](inp)

    for i in range(0, xq.shape[0], args.batch_size):
        t = xq[i : i + args.batch_size]
        run_layer(t, collect)
        count += t.shape[0] * t.shape[1]
    info = {}
    for name, m in qlins.items():
        eye = torch.eye(m.cin, device=m.weight.device, dtype=torch.float32)
        minv = m.inverse(eye).double()  # M^-1: transformed inputs are x M^-T
        h = minv @ (hess[name] / count) @ minv.T
        wt = m.transform(m.weight).double()
        q, s, z = gptq_quantize(wt, h, m.g, m.qmax)
        target = ((q - z.repeat_interleave(m.g, 1)) * s.repeat_interleave(m.g, 1)).float()
        m.weight.copy_(m.inverse(target))
        m.q_scale = nn.Parameter(s.float().clone(), requires_grad=False)
        m.q_zero = nn.Parameter((-z).float().clone(), requires_grad=False)
        # check that the method's own quantizer reproduces GPTQ's codes exactly
        x = m.transform(m.weight).view(m.cout, m.cin // m.g, m.g)
        s2, z2 = m._qparams(x)
        q2 = torch.clamp(torch.round(x / s2) + z2, 0, m.qmax).view(m.cout, m.cin)
        info[name] = {
            "code_mismatch": int((q2 != q.float()).sum()),
            "rel_weight_err": float(((wt - target.double()).pow(2).sum() / wt.pow(2).sum()).item()),
        }
        del hess[name]
    llog["gptq"] = info


def main() -> None:
    if "--gptq" in sys.argv:
        sys.argv.remove("--gptq")
        pq.STAGE2_PRE = gptq_stage
    pq.main()


if __name__ == "__main__":
    main()
