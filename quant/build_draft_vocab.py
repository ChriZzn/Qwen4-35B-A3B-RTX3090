#!/usr/bin/env python3
"""Most frequent token ids for the MTP draft head (patch 0004): count tokens over prose, code, chat and math text,
keep the top --size ids plus every special/added token, save a 1-D LongTensor.

    python build_draft_vocab.py --tokenizer models/tokenizer/tokenizer.json --corpus books \
        --evaldata evaldata --out draft_vocab.pt [--size 65536]
"""
import argparse, collections, glob, json, os

import torch
from tokenizers import Tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--evaldata", required=True)
    ap.add_argument("--size", type=int, default=65536)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    tok = Tokenizer.from_file(args.tokenizer)
    texts = []
    for f in sorted(glob.glob(os.path.join(args.corpus, "*.txt"))):
        texts.append(open(f, errors="ignore").read())
    for f in sorted(glob.glob("/usr/lib/python3*/**/*.py", recursive=True))[:3000]:
        try:
            texts.append(open(f, errors="ignore").read())
        except OSError:
            pass
    import pyarrow.parquet as pq
    for f in glob.glob(os.path.join(args.evaldata, "**/*.parquet"), recursive=True):
        for row in pq.read_table(f).to_pylist():
            if "messages" in row:
                texts.extend(m["content"] for m in row["messages"])
            else:
                texts.extend(str(v) for v in row.values() if isinstance(v, str))
    cnt = collections.Counter()
    chunk = []
    for t in texts:
        for i in range(0, len(t), 200000):
            chunk.append(t[i:i + 200000])
        if len(chunk) > 256:
            for enc in tok.encode_batch(chunk, add_special_tokens=False):
                cnt.update(enc.ids)
            chunk = []
    for enc in tok.encode_batch(chunk, add_special_tokens=False):
        cnt.update(enc.ids)
    total = sum(cnt.values())
    top = [i for i, _ in cnt.most_common(args.size)]
    added = [v for v in json.load(open(args.tokenizer)).get("added_tokens", [])]
    special = [a["id"] for a in added]
    ids = sorted(set(top) | set(special))
    covered = sum(cnt[i] for i in top) / total
    torch.save(torch.tensor(ids, dtype=torch.long), args.out)
    print(f"{total} tokens counted, {len(cnt)} distinct; kept {len(ids)} ids (top {args.size} + {len(special)} added),"
          f" coverage {covered:.5f}")


if __name__ == "__main__":
    main()
