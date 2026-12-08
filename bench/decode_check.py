#!/usr/bin/env python3
"""Decode-path check (stdlib only). Greedy-generates from eval prompts alone (c=1) and all at once (c=N), then
re-reads prompt + output with prompt_logprobs and counts how many generated tokens are the engine's own argmax.
Prefill and decode run different kernels (GEMM vs split-K GEMV, MTP verify), so a broken decode kernel shows up as
generated tokens that the prefill path ranks low. Healthy: ~96-97.5% (stock vLLM flips near-tie MoE routing between
the two paths; bench/decode_vs_ref.py showed those flips are symmetric against BF16). Broken kernels: << 90%.

    python decode_check.py --data eval.jsonl [--n 8 --prompt-len 512 --gen 256]
"""
import argparse, http.client, json, sys, threading, urllib.parse


def post(url, body, timeout=1800):
    u = urllib.parse.urlparse(url)
    c = http.client.HTTPConnection(u.hostname or "127.0.0.1", u.port or 80, timeout=timeout)
    c.request("POST", u.path, json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    data = r.read()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {data[:300]!r}")
    return json.loads(data)


def generate(url, model, ids, gen, out, i):
    r = post(url, {"model": model, "prompt": ids, "max_tokens": gen, "temperature": 0, "logprobs": 1,
                   "return_tokens_as_token_ids": True, "add_special_tokens": False, "ignore_eos": True})
    toks = r["choices"][0]["logprobs"]["tokens"]
    out[i] = [int(t.split(":", 1)[1]) for t in toks]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--prompt-len", type=int, default=512)
    ap.add_argument("--gen", type=int, default=256)
    args = ap.parse_args()
    url = args.url.rstrip("/") + "/completions"
    rows = [json.loads(l) for l in open(args.data)]
    # spread over domains
    rows = sorted(rows, key=lambda r: r["domain"])[:: max(1, len(rows) // args.n)][: args.n]
    prompts = [r["ids"][: args.prompt_len] for r in rows]

    results = {}
    solo = [None] * len(prompts)
    for i, p in enumerate(prompts):
        generate(url, args.model, p, args.gen, solo, i)
    conc = [None] * len(prompts)
    th = [threading.Thread(target=generate, args=(url, args.model, p, args.gen, conc, i)) for i, p in enumerate(prompts)]
    [t.start() for t in th]
    [t.join() for t in th]
    results["c1"], results[f"c{len(prompts)}"] = solo, conc

    bad = 0
    for name, gens in results.items():
        n = top1 = 0
        worst = 0.0
        for p, g, r in zip(prompts, gens, rows):
            full = p + g
            pl = post(url, {"model": args.model, "prompt": full, "max_tokens": 1, "temperature": 0,
                            "prompt_logprobs": 1, "add_special_tokens": False})["choices"][0]["prompt_logprobs"]
            for j in range(len(p), len(full)):
                d = {int(k): (v["logprob"] if isinstance(v, dict) else v) for k, v in pl[j].items()}
                gap = max(d.values()) - d[full[j]]
                n += 1
                top1 += gap <= 1e-6
                worst = max(worst, gap)
        frac = top1 / max(n, 1)
        # stock vLLM prefill and decode disagree on ~2.5-4% of greedy tokens at uncertain positions (MoE near-tie
        # routing), symmetric against the BF16 reference (NOTES.md); a broken decode kernel gives << 90%
        ok = frac >= 0.95
        bad += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {top1}/{n} generated tokens are the prefill argmax ({frac:.2%}),"
              f" worst logprob gap {worst:.3f}")
    same = sum(a == b for a, b in zip(results["c1"], results[f"c{len(prompts)}"]))
    agree = sum(sum(x == y for x, y in zip(a, b)) for a, b in zip(results["c1"], results[f"c{len(prompts)}"]))
    print(f"c1 vs c{len(prompts)}: {same}/{len(prompts)} identical outputs, {agree}/{len(prompts) * args.gen} tokens equal"
          " (divergence after a near-tie is expected)")
    sys.exit(bad)


if __name__ == "__main__":
    main()
