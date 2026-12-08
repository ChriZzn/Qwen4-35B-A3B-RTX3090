#!/usr/bin/env python3
"""Extend a draft vocabulary with another language: add the most frequent tokens of a text parquet (column `text`, e.g. a
wikimedia/wikipedia shard) until the list covers --coverage of its token occurrences. Prints coverage before/after on
held-out articles.

    python extend_draft_vocab.py --tokenizer tokenizer.json --base draft_vocab.pt --text de.parquet --out draft_vocab_multi.pt
"""
import argparse, collections
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer


def count(tok, texts):
    c = collections.Counter()
    for i in range(0, len(texts), 512):
        for e in tok.encode_batch(texts[i:i + 512], add_special_tokens=False):
            c.update(e.ids)
    return c


ap = argparse.ArgumentParser()
for a in ("--tokenizer", "--base", "--text", "--out"):
    ap.add_argument(a, required=True)
ap.add_argument("--articles", type=int, default=40000)
ap.add_argument("--coverage", type=float, default=0.995)
a = ap.parse_args()
tok = Tokenizer.from_file(a.tokenizer)
texts = []
for b in pq.ParquetFile(a.text).iter_batches(batch_size=4096, columns=["text"]):
    texts += [t[:20000] for t in b.column("text").to_pylist() if t and len(t) > 1500]
    if len(texts) >= a.articles + 2000:
        break
held, train = count(tok, texts[:2000]), count(tok, texts[2000:])
ids = set(torch.load(a.base).tolist())
cov = lambda c, s: sum(n for i, n in c.items() if i in s) / sum(c.values())
before, n0, total, have = cov(held, ids), len(ids), sum(train.values()), sum(n for i, n in train.items() if i in ids)
for i, n in train.most_common():
    if have / total >= a.coverage:
        break
    if i not in ids:
        ids.add(i); have += n
torch.save(torch.tensor(sorted(ids), dtype=torch.long), a.out)
print(f"{total} tokens counted; list {n0} -> {len(ids)} ids; held-out coverage {before:.4f} -> {cov(held, ids):.4f}")
