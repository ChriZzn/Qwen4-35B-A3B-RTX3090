#!/usr/bin/env python3
"""Adjudicate decode-vs-prefill disagreements with the BF16 reference (stdlib for the server part).

  gen  : greedy-generate from eval prompts on the running server (decode path), re-read prompt+output with
         prompt_logprobs (prefill path) and write ids + per-position (decode token, prefill argmax) to --work.
  judge: after quality/ref_logits.py has scored --work/seqs.jsonl, compare at every disagreement which of the two
         tokens the BF16 model prefers, and the BF16 NLL of the decode-path tokens vs the prefill-argmax tokens.

    python decode_vs_ref.py gen   --data eval.jsonl --work DIR [--n 16 --prompt-len 512 --gen 256]
    python ref_logits.py --model BF16 --data DIR/seqs.jsonl --out DIR/ref.pt
    python decode_vs_ref.py judge --work DIR
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def gen(args):
    from decode_check import generate, post
    url = args.url.rstrip("/") + "/completions"
    rows = [json.loads(l) for l in open(args.data)]
    rows = sorted(rows, key=lambda r: r["domain"])[:: max(1, len(rows) // args.n)][: args.n]
    os.makedirs(args.work, exist_ok=True)
    meta = []
    with open(os.path.join(args.work, "seqs.jsonl"), "w") as f:
        for r in rows:
            p = r["ids"][: args.prompt_len]
            out = [None]
            generate(url, args.model, p, args.gen, out, 0)
            full = p + out[0]
            pl = post(url, {"model": args.model, "prompt": full, "max_tokens": 1, "temperature": 0,
                            "prompt_logprobs": 1, "add_special_tokens": False})["choices"][0]["prompt_logprobs"]
            arg = []
            for j in range(len(p), len(full)):
                d = {int(k): (v["logprob"] if isinstance(v, dict) else v) for k, v in pl[j].items()}
                arg.append(max(d, key=d.get))
            f.write(json.dumps({"domain": r["domain"], "ids": full}) + "\n")
            meta.append({"prompt_len": len(p), "decode": out[0], "prefill_argmax": arg})
    json.dump(meta, open(os.path.join(args.work, "meta.json"), "w"))
    n = sum(len(m["decode"]) for m in meta)
    dis = sum(a != b for m in meta for a, b in zip(m["decode"], m["prefill_argmax"]))
    print(f"generated {n} tokens, {dis} decode/prefill disagreements ({dis / n:.2%})")


def judge(args):
    import torch
    ref = torch.load(os.path.join(args.work, "ref.pt"))
    meta = json.load(open(os.path.join(args.work, "meta.json")))
    prefer_prefill = prefer_decode = unknown = 0
    nll_dec = nll_pre = 0.0
    top1_dec = top1_pre = n = 0
    for s, m in zip(ref["seqs"], meta):
        ids, top_ids, top_lp = s["ids"].tolist(), s["top_ids"].long(), s["top_lp"].float()
        L = m["prompt_len"]
        for i, (td, tp) in enumerate(zip(m["decode"], m["prefill_argmax"])):
            pos = L + i - 1  # logits at pos predict token pos+1 = L+i
            row = dict(zip(top_ids[pos].tolist(), top_lp[pos].tolist()))
            floor = float(top_lp[pos, -1])
            ld, lp = row.get(td, floor), row.get(tp, floor)
            n += 1
            top1_dec += td == int(top_ids[pos, 0])
            top1_pre += tp == int(top_ids[pos, 0])
            nll_dec -= ld
            nll_pre -= lp
            if td != tp:
                if td not in row and tp not in row:
                    unknown += 1
                elif lp > ld:
                    prefer_prefill += 1
                else:
                    prefer_decode += 1
    dis = prefer_prefill + prefer_decode + unknown
    print(f"{n} positions, {dis} disagreements: BF16 prefers the prefill token {prefer_prefill}, the decode token "
          f"{prefer_decode}, neither in top-K {unknown}")
    print(f"BF16 top-1 agreement: decode tokens {top1_dec / n:.4f}, prefill argmax {top1_pre / n:.4f}")
    print(f"BF16 mean NLL of the chosen tokens: decode {nll_dec / n:.4f}, prefill argmax {nll_pre / n:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["gen", "judge"])
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--data")
    ap.add_argument("--work", required=True)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--prompt-len", type=int, default=512)
    ap.add_argument("--gen", type=int, default=256)
    args = ap.parse_args()
    gen(args) if args.mode == "gen" else judge(args)


if __name__ == "__main__":
    main()
