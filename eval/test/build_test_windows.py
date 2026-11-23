"""Build the hidden test's token windows (eval/test/test_windows.json).

Held-out text: WikiText-2 raw *test* split and C4 en *validation* shard 00000
(fetched by eval/test/fetch_sources.sh into eval/test/sources/). Each source is
joined into one stream and cut into non-overlapping 2048-token windows; a fixed,
evenly spaced subset of windows is kept. Run once; the JSON is committed.
Requires ``tokenizers`` and ``pyarrow``.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = HERE / "sources"
OUT = HERE / "test_windows.json"
TOKENIZER = ROOT / "data" / "downloads" / "qwen3-0.6b-base" / "tokenizer.json"
SEQ_LEN = 2048
N_WINDOWS = {"wikitext2": 8, "c4": 8}
C4_DOCS = 3000


def _even_pick(n_total: int, k: int) -> list[int]:
    if k >= n_total:
        return list(range(n_total))
    return sorted({round(i * (n_total - 1) / (k - 1)) for i in range(k)})


def main() -> None:
    if OUT.exists():
        print(f"present: {OUT}")
        return
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(TOKENIZER))
    wiki = pq.read_table(SRC / "wikitext2_test.parquet", columns=["text"]).column("text").to_pylist()
    with gzip.open(SRC / "c4_validation_00000.json.gz", "rt", encoding="utf-8") as f:
        c4 = [json.loads(line)["text"] for _, line in zip(range(C4_DOCS), f)]
    streams = {"wikitext2": "\n\n".join(wiki), "c4": "\n\n".join(c4)}
    payload = {"seq_len": SEQ_LEN, "windows": {}, "provenance": {}}
    for name, text in streams.items():
        ids = tok.encode(text, add_special_tokens=False).ids
        n_total = len(ids) // SEQ_LEN
        pick = _even_pick(n_total, N_WINDOWS[name])
        payload["windows"][name] = [ids[k * SEQ_LEN : (k + 1) * SEQ_LEN] for k in pick]
        payload["provenance"][name] = {
            "stream_tokens": len(ids),
            "available_windows": n_total,
            "picked_window_indices": pick,
            "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
        }
        print(f"{name}: {len(ids)} tokens, {n_total} windows, picked {pick}")
    OUT.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
