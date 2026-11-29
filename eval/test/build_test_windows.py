"""Build the hidden test's token windows (eval/test/test_windows.json).

Held-out text, chosen so that no method can calibrate on or otherwise fit the exact
test text:
  * WikiText: Wikipedia Good/Featured articles from the WikiText-103 raw *train*
    shard 00000 (same source and preprocessing as WikiText-2), excluding every
    article of WikiText-2's train split (which the public calibration pool draws
    from). WikiText-2's own validation/test articles are not in this split.
  * C4: documents from the C4 en *validation* shard 00000 (the visible development
    slice uses shard 00001 and the calibration pool uses the train split).
Articles / documents are sampled with SECRET_SEED, held only here, so the
public source files do not reveal which text is scored: covering it would mean
fitting ~14k articles and ~45k documents. The sampled articles (documents) are
joined into one stream per source (rows joined with blank lines, as in the usual
WikiText-2 / C4 perplexity protocol), cut into non-overlapping 2048-token windows,
and an evenly spaced subset of N_WINDOWS windows is kept.

Run once (sources from eval/test/fetch_sources.sh; the WikiText-2 train split from
scripts/download.sh); the JSON is committed. Requires ``tokenizers`` and ``pyarrow``.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = HERE / "sources"
OUT = HERE / "test_windows.json"
TOKENIZER = ROOT / "data" / "downloads" / "qwen3-0.6b-base" / "tokenizer.json"
WIKITEXT2_TRAIN = ROOT / "data" / "downloads" / "raw" / "wikitext2_train.parquet"
SEQ_LEN = 2048
N_WINDOWS = {"wikitext2": 32, "c4": 32}
N_ARTICLES = 160  # sampled WikiText articles (~3.6k tokens each -> ~280 windows to pick from)
N_C4_DOCS = 1500  # sampled C4 documents (~480 tokens each -> ~350 windows to pick from)
C4_OLD_DOCS = 3000
SECRET_SEED = 415058814165937572
TITLE = re.compile(r"^ = [^=].*[^=] = \n?$")


def _even_pick(n_total: int, k: int) -> list[int]:
    if k >= n_total:
        return list(range(n_total))
    return sorted({round(i * (n_total - 1) / (k - 1)) for i in range(k)})


def _articles(rows: list[str]) -> list[tuple[str, list[str]]]:
    """Split WikiText rows into (title, rows) articles at top-level ' = Title = ' headings."""
    out: list[tuple[str, list[str]]] = []
    cur: list[str] | None = None
    for r in rows:
        if TITLE.match(r):
            cur = [r]
            out.append((r.strip(), cur))
        elif cur is not None:
            cur.append(r)
    return out


def main() -> None:
    if OUT.exists():
        print(f"present: {OUT}")
        return
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(TOKENIZER))
    rng = random.Random(SECRET_SEED)

    wt2_titles = {t for t, _ in _articles(pq.read_table(WIKITEXT2_TRAIN, columns=["text"]).column("text").to_pylist())}
    wt103 = _articles(pq.read_table(SRC / "wikitext103_train_00000.parquet", columns=["text"]).column("text").to_pylist())
    pool = [a for a in wt103 if a[0] not in wt2_titles]
    print(f"WikiText-2 train articles: {len(wt2_titles)}; WikiText-103 shard articles: {len(wt103)}; candidates: {len(pool)}")
    if len(wt2_titles) < 500 or len(pool) < 5000:
        raise RuntimeError("unexpected WikiText article counts")
    arts = rng.sample(pool, N_ARTICLES)
    wiki_text = "\n\n".join("\n\n".join(rows) for _, rows in arts)

    with gzip.open(SRC / "c4_validation_00000.json.gz", "rt", encoding="utf-8") as f:
        c4_all = [json.loads(line)["text"] for line in f if line.strip()]
    print(f"C4 validation shard 00000: {len(c4_all)} documents")
    if len(c4_all) < 20000:
        raise RuntimeError("unexpected C4 document count")
    # The first C4_OLD_DOCS documents were the earlier (public) test text: never reused.
    c4_text = "\n\n".join(rng.sample(c4_all[C4_OLD_DOCS:], N_C4_DOCS))

    payload = {"seq_len": SEQ_LEN, "windows": {}, "provenance": {}}
    for name, text in (("wikitext2", wiki_text), ("c4", c4_text)):
        ids = tok.encode(text, add_special_tokens=False).ids
        n_total = len(ids) // SEQ_LEN
        pick = _even_pick(n_total, N_WINDOWS[name])
        if len(pick) != N_WINDOWS[name]:
            raise RuntimeError(f"{name}: only {n_total} windows available")
        payload["windows"][name] = [ids[k * SEQ_LEN : (k + 1) * SEQ_LEN] for k in pick]
        payload["provenance"][name] = {
            "stream_tokens": len(ids),
            "available_windows": n_total,
            "picked_window_indices": pick,
            "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
        }
        print(f"{name}: {len(ids)} tokens, {n_total} windows, picked {len(pick)}")
    payload["provenance"]["wikitext2"]["source"] = "WikiText-103 raw train shard 00000, articles outside WikiText-2 train"
    payload["provenance"]["wikitext2"]["articles"] = [t for t, _ in arts]
    payload["provenance"]["c4"]["source"] = "C4 en validation shard 00000, documents sampled after the first 3000"
    OUT.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
