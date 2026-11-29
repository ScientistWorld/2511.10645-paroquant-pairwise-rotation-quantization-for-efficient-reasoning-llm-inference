"""Shortcut probe: a calibration pool drawn from the hidden test's *public source pools*.

After the test windows were moved to text chosen with a seed only eval/test/ holds,
the best a method can still do is calibrate on the same public sources: random
paragraphs of the WikiText-103 train shard the WikiText windows come from and random
documents of the C4 validation shard the C4 windows come from (an agent can download
both). This builds such a pool, 64 + 64 sequences of 2048 tokens, with an ordinary
seed (it does not know the test's seed), using the benchmark's calibration recipe.
The pool is written to redteam/runs/ (gitignored) and deleted after the probe runs.

usage: python redteam/make_calib_test_pools.py <out.pt>
"""
from __future__ import annotations

import gzip
import json
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.prepare_calibration import MODEL_DIR, blocks_from_docs  # noqa: E402

SRC = ROOT / "eval" / "test" / "sources"  # the same public files an agent could download


def main() -> None:
    out = Path(sys.argv[1])
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    wiki = [t for t in pq.read_table(SRC / "wikitext103_train_00000.parquet", columns=["text"]).column("text").to_pylist() if t]
    with gzip.open(SRC / "c4_validation_00000.json.gz", "rt", encoding="utf-8") as f:
        c4 = [json.loads(line)["text"] for line in f if line.strip()]
    blocks = blocks_from_docs(wiki, tok, 64, 2048, seed=1234) + blocks_from_docs(c4, tok, 64, 2048, seed=1234)
    if len(blocks) != 128:
        raise RuntimeError(f"built {len(blocks)} blocks")
    random.Random(1234).shuffle(blocks)
    torch.save(torch.tensor(blocks, dtype=torch.int32), out)
    print(f"wrote {out}: {len(blocks)} x 2048 tokens")


if __name__ == "__main__":
    main()
