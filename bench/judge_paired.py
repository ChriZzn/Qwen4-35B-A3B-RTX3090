#!/usr/bin/env python3
"""Paired comparison of two gen_judge chat runs over the same prompts: per-answer BF16 NLL and top-1 agreement, mean
difference (B - A) with a bootstrap interval over answers (tokens inside one answer are not independent)."""
import json, os, random, sys
import torch


def load(w):
    ref, meta = torch.load(os.path.join(w, "ref.pt")), json.load(open(os.path.join(w, "meta.json")))
    out = []
    for s, m in zip(ref["seqs"], meta):
        L, g = m["prompt_len"], m["gen"]
        pos = range(L - 1, L - 1 + len(g))
        out.append((sum(float(s["nll"][p]) for p in pos) / len(g), sum(int(s["top_ids"][p, 0]) == t for p, t in zip(pos, g)) / len(g), g))
    return out


a, b = load(sys.argv[1]), load(sys.argv[2])
assert len(a) == len(b)
same = [next((i for i, (x, y) in enumerate(zip(p[2], q[2])) if x != y), len(p[2])) for p, q in zip(a, b)]
print(f"{len(a)} answers; first differing token: median {sorted(same)[len(same) // 2]}, identical answers {sum(s >= 250 for s in same)}")
rng = random.Random(0)
for k, name in ((0, "NLL"), (1, "top-1 agreement")):
    d = [q[k] - p[k] for p, q in zip(a, b)]
    bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(20000))
    print(f"{name}: A {sum(p[k] for p in a) / len(a):.4f}  B {sum(q[k] for q in b) / len(b):.4f}  diff {sum(d) / len(d):+.4f}  "
          f"95% interval [{bs[500]:+.4f}, {bs[19500]:+.4f}]  B higher in {sum(x > 0 for x in d)}/{len(d)}")
