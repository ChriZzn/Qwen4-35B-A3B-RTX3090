#!/usr/bin/env python3
"""Compare two ref_logits.py outputs over the same sequences (A = BF16 reference, B = a quantized weight set).

KL(A||B) is computed over A's top-K tokens (K = 1000 by default: > 0.999 of the mass almost everywhere); a token
missing from B's top-K gets B's K-th log-prob. Reported overall and per domain (if the eval file is given):
KL mean / median / p99, top-1 agreement, dNLL, and the share of 'sure' positions (A's top-1 p >= 0.9) that flip.

    python compare_ref.py ref_bf16.pt ref_quant.pt [--eval eval.jsonl]
"""
import argparse, json, math

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--eval")
    args = ap.parse_args()
    A, B = torch.load(args.a), torch.load(args.b)
    doms = [json.loads(l).get("domain", "all") for l in open(args.eval)] if args.eval else None
    rows = []
    for i, (sa, sb) in enumerate(zip(A["seqs"], B["seqs"])):
        assert torch.equal(sa["ids"], sb["ids"]), f"sequence {i} differs"
        la, lb = sa["top_lp"].float(), sb["top_lp"].float()
        ia, ib = sa["top_ids"].long(), sb["top_ids"].long()
        T = la.shape[0]
        for t in range(T):
            pa = la[t].exp()
            bmap = torch.full((int(max(ia[t].max(), ib[t].max())) + 1,), float(lb[t, -1]))
            bmap[ib[t]] = lb[t]
            lbt = bmap[ia[t]]
            mass = pa.sum().item()
            kl = (pa * (la[t] - lbt)).sum().item()
            # remaining mass of A outside its top-K, compared with B's remaining mass on the same set
            qa_rest = max(1e-12, 1 - mass)
            qb_rest = max(1e-12, 1 - lbt.exp().sum().item())
            kl += qa_rest * (math.log(qa_rest) - math.log(qb_rest))
            rows.append({"dom": doms[i] if doms else "all", "kl": max(kl, 0.0), "top1": int(ia[t, 0] == ib[t, 0]),
                         "dnll": float(sb["nll"][t] - sa["nll"][t]), "sure": pa[0].item() >= 0.9,
                         "flip": int(ia[t, 0] != ib[t, 0])})

    def summ(rs):
        kls = sorted(r["kl"] for r in rs)
        sure = [r for r in rs if r["sure"]]
        return {"n": len(rs), "KL": sum(kls) / len(kls), "KL_median": kls[len(kls) // 2],
                "KL_p99": kls[int(len(kls) * 0.99)], "top1": sum(r["top1"] for r in rs) / len(rs),
                "dNLL": sum(r["dnll"] for r in rs) / len(rs),
                "sure_flip": sum(r["flip"] for r in sure) / max(1, len(sure))}
    out = {"all": summ(rows)}
    for d in sorted(set(r["dom"] for r in rows)):
        out[d] = summ([r for r in rows if r["dom"] == d])
    for k, v in out.items():
        print(f"{k:6s} n={v['n']:6d} KL {v['KL']:.5f} (med {v['KL_median']:.5f}, p99 {v['KL_p99']:.4f}) "
              f"top1 {v['top1']:.4f} dNLL {v['dNLL']:+.5f} sure-flip {v['sure_flip']:.4f}")


if __name__ == "__main__":
    main()
