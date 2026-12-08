#!/usr/bin/env python3
"""Score a serving engine against the BF16 reference (ref_logits.py output), teacher-forced.

For each reference sequence the engine gets the exact token ids as a prompt (POST /v1/completions, max_tokens 1,
vLLM's `prompt_logprobs`) and returns, per position, the log-prob of the true token and its top-K. Reported:
  dNLL     mean(NLL_engine - NLL_ref) over all scored positions (exact; 0 = same as BF16)
  top1     share of positions where the engine's most likely token is the reference's most likely token
  KL       approximate KL(engine || ref) over the engine's top-K (ref log-probs looked up in the ref's top-1000;
           a token outside it gets the ref's 1000th log-prob), plus the tail mass term
  sure_flip share of positions where ref p(top1) >= 0.9 and the engine's top1 differs

    python score.py --ref ref.pt --url http://127.0.0.1:8000/v1 --model qwen4-35b-a3b [--k 20] [--out res.json]
"""
import argparse, http.client, json, math, sys, time, urllib.parse

import torch


def post(url, body, timeout=3600):
    u = urllib.parse.urlparse(url)
    c = http.client.HTTPConnection(u.hostname or "127.0.0.1", u.port or 80, timeout=timeout)
    c.request("POST", u.path, json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    data = r.read()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {data[:400]!r}")
    return json.loads(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out")
    args = ap.parse_args()
    ref = torch.load(args.ref)
    seqs = ref["seqs"][: args.limit or None]
    tot = {"n": 0, "dnll": 0.0, "top1": 0, "kl": 0.0, "sure": 0, "sure_flip": 0, "nll_ref": 0.0, "nll_eng": 0.0}
    per_seq = []
    t0 = time.time()
    for si, s in enumerate(seqs):
        ids = s["ids"].tolist()
        r = post(args.url.rstrip("/") + "/completions",
                 {"model": args.model, "prompt": ids, "max_tokens": 1, "temperature": 0,
                  "prompt_logprobs": args.k, "add_special_tokens": False})
        pl = r["choices"][0].get("prompt_logprobs")
        if pl is None:
            sys.exit("engine returned no prompt_logprobs")
        n = len(ids) - 1
        st = {"n": 0, "dnll": 0.0, "top1": 0, "kl": 0.0}
        for i in range(1, len(ids)):
            d = pl[i]
            if not d:
                continue
            d = {int(k): (v["logprob"] if isinstance(v, dict) else v) for k, v in d.items()}
            tgt = ids[i]
            nll_e = -d[tgt]
            nll_r = float(s["nll"][i - 1])
            ref_ids = s["top_ids"][i - 1]
            ref_lp = s["top_lp"][i - 1].float()
            ref_map = dict(zip(ref_ids.tolist(), ref_lp.tolist()))
            floor = float(ref_lp[-1])
            eng_top = max(d.items(), key=lambda kv: kv[1])[0]
            ref_top = int(ref_ids[0])
            # KL(engine||ref) over the engine's returned tokens (top-K + target), tail lumped
            items = sorted(d.items(), key=lambda kv: -kv[1])[: args.k]
            kl, pq = 0.0, 0.0
            pr_sum = 0.0
            for tok, lq in items:
                q = math.exp(lq)
                lr = ref_map.get(tok, floor)
                kl += q * (lq - lr)
                pq += q
                pr_sum += math.exp(lr)
            tail_q, tail_r = max(1e-9, 1 - pq), max(1e-9, 1 - pr_sum)
            kl += tail_q * (math.log(tail_q) - math.log(tail_r))
            st["n"] += 1
            st["dnll"] += nll_e - nll_r
            st["top1"] += int(eng_top == ref_top)
            st["kl"] += kl
            tot["nll_ref"] += nll_r
            tot["nll_eng"] += nll_e
            if math.exp(float(ref_lp[0])) >= 0.9:
                tot["sure"] += 1
                tot["sure_flip"] += int(eng_top != ref_top)
        for k in ("n", "dnll", "top1", "kl"):
            tot[k] += st[k]
        per_seq.append({k: (v / st["n"] if k != "n" else v) for k, v in st.items()})
        print(f"  seq {si:3d}: {st['n']} pos, dNLL {st['dnll'] / st['n']:+.4f}, top1 {st['top1'] / st['n']:.3f}, "
              f"KL {st['kl'] / st['n']:.4f}", flush=True)
    n = tot["n"]
    res = {"positions": n, "dNLL": tot["dnll"] / n, "top1": tot["top1"] / n, "KL": tot["kl"] / n,
           "NLL_ref": tot["nll_ref"] / n, "NLL_engine": tot["nll_eng"] / n,
           "PPL_ref": math.exp(tot["nll_ref"] / n), "PPL_engine": math.exp(tot["nll_eng"] / n),
           "sure_positions": tot["sure"], "sure_flip": tot["sure_flip"] / max(1, tot["sure"]),
           "seconds": time.time() - t0}
    print(json.dumps(res, indent=1))
    if args.out:
        json.dump({"summary": res, "per_seq": per_seq}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
