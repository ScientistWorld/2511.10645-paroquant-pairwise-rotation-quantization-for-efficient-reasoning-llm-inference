"""Minimal, dependency-free Qwen3 decoder (pure PyTorch) for this benchmark.

Method-agnostic utility: loads the pinned Qwen3-0.6B-Base checkpoint from
``data/downloads/qwen3-0.6b-base`` and runs the transformer with a pluggable
linear-layer callback, so a quantization method can substitute its own
linear layers. Matches Hugging Face ``Qwen3ForCausalLM`` (RMSNorm, per-head
q/k RMSNorm, rotary embeddings, grouped-query attention, SwiGLU MLP, tied
LM head).

Linear weights use the ``nn.Linear`` layout ``[out_features, in_features]``
and are applied as ``y = x @ W.T``.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "data" / "downloads" / "qwen3-0.6b-base"

LINEAR_NAMES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)

_ST_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}

LinearFn = Callable[[int, str, torch.Tensor], torch.Tensor]


def load_config(model_dir: Path | str = MODEL_DIR) -> dict:
    return json.loads((Path(model_dir) / "config.json").read_text())


def load_state_dict(model_dir: Path | str = MODEL_DIR, device: str | torch.device = "cpu") -> dict[str, torch.Tensor]:
    """Read model.safetensors without the safetensors package; returns fp32 tensors."""
    path = Path(model_dir) / "model.safetensors"
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
        data = bytearray(path.stat().st_size - 8 - header_len)
        f.readinto(data)
    out: dict[str, torch.Tensor] = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        start, end = meta["data_offsets"]
        t = torch.frombuffer(data, dtype=_ST_DTYPES[meta["dtype"]], count=(end - start) // _ST_DTYPES[meta["dtype"]].itemsize, offset=start)
        out[name] = t.reshape(meta["shape"]).to(device=device, dtype=torch.float32)
    del data
    if "lm_head.weight" not in out:
        out["lm_head.weight"] = out["model.embed_tokens.weight"]
    return out


def linear_weight_name(layer: int, name: str) -> str:
    return f"model.layers.{layer}.{name}.weight"


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    var = x.pow(2).mean(-1, keepdim=True)
    return weight * (x * torch.rsqrt(var + eps))


def rope_tables(seq_len: int, cfg: dict, device) -> tuple[torch.Tensor, torch.Tensor]:
    head_dim = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    inv_freq = 1.0 / (cfg["rope_theta"] ** (torch.arange(0, head_dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def fp_linear(sd: dict[str, torch.Tensor]) -> LinearFn:
    def _fn(layer: int, name: str, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, sd[linear_weight_name(layer, name)])
    return _fn


def layer_forward(
    h: torch.Tensor,
    layer: int,
    sd: dict[str, torch.Tensor],
    cfg: dict,
    rope: tuple[torch.Tensor, torch.Tensor],
    linear: LinearFn,
) -> torch.Tensor:
    """One decoder layer. ``h``: [batch, seq, hidden]."""
    p = f"model.layers.{layer}."
    eps = cfg["rms_norm_eps"]
    nh, nkv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    hd = cfg.get("head_dim") or cfg["hidden_size"] // nh
    bsz, seq, _ = h.shape
    cos, sin = rope
    cos, sin = cos[:seq], sin[:seq]

    x = rms_norm(h, sd[p + "input_layernorm.weight"], eps)
    q = linear(layer, "self_attn.q_proj", x).view(bsz, seq, nh, hd)
    k = linear(layer, "self_attn.k_proj", x).view(bsz, seq, nkv, hd)
    v = linear(layer, "self_attn.v_proj", x).view(bsz, seq, nkv, hd)
    q = rms_norm(q, sd[p + "self_attn.q_norm.weight"], eps).transpose(1, 2)
    k = rms_norm(k, sd[p + "self_attn.k_norm.weight"], eps).transpose(1, 2)
    v = v.transpose(1, 2)
    q = q * cos + _rotate_half(q) * sin
    k = k * cos + _rotate_half(k) * sin
    if nkv != nh:
        k = k.repeat_interleave(nh // nkv, dim=1)
        v = v.repeat_interleave(nh // nkv, dim=1)
    a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    a = a.transpose(1, 2).reshape(bsz, seq, nh * hd)
    h = h + linear(layer, "self_attn.o_proj", a)

    x = rms_norm(h, sd[p + "post_attention_layernorm.weight"], eps)
    g = linear(layer, "mlp.gate_proj", x)
    u = linear(layer, "mlp.up_proj", x)
    h = h + linear(layer, "mlp.down_proj", F.silu(g) * u)
    return h


def embed(tokens: torch.Tensor, sd: dict[str, torch.Tensor]) -> torch.Tensor:
    return sd["model.embed_tokens.weight"][tokens]


@torch.no_grad()
def sequence_nll(
    tokens: torch.Tensor,
    sd: dict[str, torch.Tensor],
    cfg: dict,
    linear: LinearFn,
    chunk: int = 256,
) -> torch.Tensor:
    """Summed next-token negative log-likelihood (nats) per sequence. tokens: [B, L]."""
    tokens = tokens.to(sd["model.embed_tokens.weight"].device)
    bsz, seq = tokens.shape
    rope = rope_tables(seq, cfg, tokens.device)
    h = embed(tokens, sd)
    for layer in range(cfg["num_hidden_layers"]):
        h = layer_forward(h, layer, sd, cfg, rope, linear)
    h = rms_norm(h, sd["model.norm.weight"], cfg["rms_norm_eps"])[:, :-1]
    targets = tokens[:, 1:]
    total = torch.zeros(bsz, dtype=torch.float64, device=tokens.device)
    for s in range(0, seq - 1, chunk):
        logits = F.linear(h[:, s : s + chunk], sd["lm_head.weight"])
        lp = torch.log_softmax(logits.float(), dim=-1)
        total += -lp.gather(-1, targets[:, s : s + chunk, None]).squeeze(-1).double().sum(1)
    return total
