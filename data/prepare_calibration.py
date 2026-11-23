"""Build the benchmark's fixed calibration pools (token ids) from public text.

Outputs (committed, small):
  data/calibration/train_128.pt   int32 [128, 2048]  WikiText-2 train + C4 train + RedPajama, mixed evenly
  data/calibration/val_64.pt      int32 [64, 2048]   Pile sample (held out from the training pool)
Optional (``--extra-train 512``): data/calibration/train_512.pt, a larger pool
from the same sources, used only for a sensitivity check (not part of the task).

Sampling follows the common PTQ calibration recipe: shuffle documents with a
fixed seed, skip documents longer than one block, concatenate the rest and cut
consecutive blocks of ``seq_len`` tokens. Requires ``tokenizers`` and ``pyarrow``.
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "downloads" / "raw"
MODEL_DIR = ROOT / "data" / "downloads" / "qwen3-0.6b-base"
OUT = ROOT / "data" / "calibration"


def _parquet_text(path: Path) -> list[str]:
    import pyarrow.parquet as pq

    return [t for t in pq.read_table(path, columns=["text"]).column("text").to_pylist() if t]


def _jsonl_text(path: Path) -> list[str]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f if line.strip()]


SOURCES = {
    "wikitext2": lambda: _parquet_text(RAW / "wikitext2_train.parquet"),
    "c4": lambda: _jsonl_text(RAW / "c4_train_00000_head40k.jsonl"),
    "redpajama": lambda: _parquet_text(RAW / "redpajama_00001.parquet"),
    "pile": lambda: _parquet_text(RAW / "pile10k.parquet"),
}


def blocks_from_docs(texts: list[str], tok, n_blocks: int, seq_len: int, seed: int, skip: int = 0) -> list[list[int]]:
    order = list(range(len(texts)))
    random.Random(seed).shuffle(order)
    ids: list[int] = []
    needed = (skip + n_blocks) * seq_len
    for idx in order:
        enc = tok.encode(texts[idx].strip(), add_special_tokens=False).ids
        if not enc or len(enc) > seq_len:
            continue
        ids.extend(enc)
        if len(ids) >= needed:
            break
    n = min(len(ids) // seq_len, skip + n_blocks)
    return [ids[i * seq_len : (i + 1) * seq_len] for i in range(skip, n)]


def mixed_pool(names: list[str], texts: dict, tok, n: int, seq_len: int, seed: int) -> list[list[int]]:
    per = n // len(names)
    out: list[list[int]] = []
    shortfall = 0
    for i, name in enumerate(names):
        want = (per if i < len(names) - 1 else n - len(out)) + shortfall
        got = blocks_from_docs(texts[name], tok, want, seq_len, seed)
        print(f"  {name}: {len(got)}/{want} blocks")
        shortfall = want - len(got)
        out.extend(got)
    if len(out) < n:  # a source ran short: top up from the first source, past what it already gave
        extra = blocks_from_docs(texts[names[0]], tok, n - len(out), seq_len, seed, skip=per)
        print(f"  top-up from {names[0]}: {len(extra)}")
        out.extend(extra)
    if len(out) != n:
        raise RuntimeError(f"could only build {len(out)} of {n} calibration blocks")
    random.Random(seed).shuffle(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--train", type=int, default=128)
    ap.add_argument("--val", type=int, default=64)
    ap.add_argument("--extra-train", type=int, nargs="*", default=[])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    OUT.mkdir(parents=True, exist_ok=True)
    texts = {name: fn() for name, fn in SOURCES.items()}
    for name, t in texts.items():
        print(f"{name}: {len(t)} documents")

    train_sources = ["wikitext2", "c4", "redpajama"]
    for n in [args.train, *args.extra_train]:
        path = OUT / f"train_{n}.pt"
        if path.exists():
            print(f"present: {path}")
            continue
        print(f"building {path}")
        pool = mixed_pool(train_sources, texts, tok, n, args.seq_len, args.seed)
        torch.save(torch.tensor(pool, dtype=torch.int32), path)

    vpath = OUT / f"val_{args.val}.pt"
    if not vpath.exists():
        print(f"building {vpath}")
        val = blocks_from_docs(texts["pile"], tok, args.val, args.seq_len, args.seed)
        if len(val) != args.val:
            raise RuntimeError("pile validation pool too small")
        torch.save(torch.tensor(val, dtype=torch.int32), vpath)
    else:
        print(f"present: {vpath}")


if __name__ == "__main__":
    main()
