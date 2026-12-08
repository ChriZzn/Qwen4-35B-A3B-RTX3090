#!/usr/bin/env python3
"""Engine-agnostic benchmark for an OpenAI-compatible chat server (stdlib only).

Tests (pick with --tests, comma separated):
  decode   one request at a time, 4 kinds of text (prose, code, json, agentic), greedy
  conc     N requests at once for N in --conc (aggregate and per-request decode tok/s)
  prefill  unseen prompts of --prefill-lens tokens (approx), max_tokens=1 -> prompt tok/s from TTFT
  prefix   the same long prompt twice: cold TTFT vs warm TTFT (prefix cache)

Decode tok/s of a request = (completion_tokens - 1) / (t_last_chunk - t_first_chunk).
Thinking is turned off through --extra (JSON merged into every request body).
"""
import argparse, http.client, json, random, statistics, threading, time, urllib.parse
import os as _os
OFF = _os.environ.get("BENCH_EFFORT_OFF", "off")  # vLLM qwen4 template: "off"; TensorFold: "none"

PROMPTS = {
    "prose": "Write a long, detailed short story (at least 800 words) about a lighthouse keeper who discovers a message in a bottle. Use rich descriptions.",
    "code": "Write a complete, well-commented Python implementation of a red-black tree with insert, delete, search and in-order traversal, plus unit tests using unittest. Output only code.",
    "json": "Generate a JSON array of 25 fictional employees. Each object must have: id (int), name, email, department, title, salary (int), start_date (YYYY-MM-DD), skills (array of 4 strings), manager_id (int or null), address {street, city, zip, country}. Output only the JSON.",
    "agentic": "You are a coding agent. The user's repository has a failing CI job: `pytest tests/test_api.py::test_create_user` fails with `KeyError: 'email'` in `app/routes/users.py` line 42, where the handler reads `payload['email']`. Explain step by step how you would investigate, list the exact shell commands you would run, then write the patched handler with input validation, and a new regression test.",
}

FILLER_WORDS = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau "
                "upsilon phi chi psi omega river mountain forest ocean desert valley canyon glacier meadow island "
                "harbor bridge tower castle village market library garden orchard vineyard quarry mill forge").split()


class Client:
    def __init__(self, url, model, api_key=None, extra=None, timeout=3600):
        u = urllib.parse.urlparse(url)
        self.host, self.port = u.hostname or "127.0.0.1", u.port or (443 if u.scheme == "https" else 80)
        self.base = u.path.rstrip("/")
        self.model, self.api_key, self.extra, self.timeout = model, api_key, extra or {}, timeout

    def chat(self, messages, max_tokens, temperature=0.0, extra=None):
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens,
                "temperature": temperature, "stream": True, "stream_options": {"include_usage": True}}
        body.update(self.extra)
        if extra:
            body.update(extra)
        hdr = {"Content-Type": "application/json"}
        if self.api_key:
            hdr["Authorization"] = f"Bearer {self.api_key}"
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        t0 = time.perf_counter()
        conn.request("POST", self.base + "/chat/completions", json.dumps(body), hdr)
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {resp.read()[:500]!r}")
        t_first = t_last = None
        n_chunks, usage, text = 0, None, []
        while True:
            line = resp.readline()
            if not line:
                break
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                piece = (d.get("content") or "") + (d.get("reasoning_content") or d.get("reasoning") or "")
                if piece:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    n_chunks += 1
                    text.append(piece)
        conn.close()
        t_end = time.perf_counter()
        ct = (usage or {}).get("completion_tokens") or n_chunks
        pt = (usage or {}).get("prompt_tokens")
        return {"t0": t0, "t_first": t_first, "t_last": t_last, "t_end": t_end,
                "ttft": (t_first - t0) if t_first else None, "completion_tokens": ct, "prompt_tokens": pt,
                "chunks": n_chunks, "text": "".join(text),
                "decode_tps": (ct - 1) / (t_last - t_first) if t_first and t_last and t_last > t_first and ct > 1 else None}


def filler(n_words, seed):
    rnd = random.Random(seed)
    return " ".join(rnd.choice(FILLER_WORDS) for _ in range(n_words))


def test_decode(c, args, out):
    res = {}
    for kind, p in PROMPTS.items():
        runs = []
        for i in range(args.repeats):
            r = c.chat([{"role": "user", "content": p}], args.max_tokens)
            runs.append(r)
            print(f"  decode {kind:8s} run{i}: {r['completion_tokens']} tok, {r['decode_tps']:.1f} tok/s, ttft {r['ttft']:.3f}s", flush=True)
        res[kind] = {"decode_tps_median": statistics.median([x["decode_tps"] for x in runs]),
                     "decode_tps_all": [x["decode_tps"] for x in runs],
                     "tokens": [x["completion_tokens"] for x in runs], "ttft": [x["ttft"] for x in runs]}
    out["decode"] = res


def test_conc(c, args, out):
    res = {}
    kinds = list(PROMPTS)
    for n in args.conc:
        results = [None] * n
        def work(i):
            # unique suffix per request: no shared decode text, but prompts differ only at the end
            p = PROMPTS[kinds[i % len(kinds)]] + f"\n(Request id {i}-{random.random():.6f})"
            results[i] = c.chat([{"role": "user", "content": p}], args.conc_tokens)
        ths = [threading.Thread(target=work, args=(i,)) for i in range(n)]
        t0 = time.perf_counter()
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        wall = time.perf_counter() - t0
        tot = sum(r["completion_tokens"] for r in results)
        # steady window: from the last first-token to the first last-token (all requests decoding)
        w0 = max(r["t_first"] for r in results)
        w1 = min(r["t_last"] for r in results)
        steady = None
        if w1 > w0:
            # tokens produced in window, estimated per request by its own rate
            steady = sum(r["decode_tps"] for r in results if r["decode_tps"])
        res[n] = {"aggregate_tps_wall": tot / wall, "sum_of_rates": steady,
                  "per_req_median": statistics.median([r["decode_tps"] for r in results if r["decode_tps"]]),
                  "ttft_max": max(r["ttft"] for r in results), "tokens": tot, "wall": wall}
        print(f"  conc {n:3d}: aggregate {tot / wall:.1f} tok/s (wall), sum of rates {steady or 0:.1f}, "
              f"per-req median {res[n]['per_req_median']:.1f}, max ttft {res[n]['ttft_max']:.2f}s", flush=True)
    out["conc"] = res


def test_prefill(c, args, out):
    res = {}
    for L in args.prefill_lens:
        runs = []
        for i in range(args.repeats):
            words = int(L * 0.75)  # ~1.33 tokens per filler word (rough); real count from usage
            p = f"[{random.random():.9f}] " + filler(words, seed=random.random()) + "\nSummarize the text above in one sentence."
            r = c.chat([{"role": "user", "content": p}], 1)
            pt = r["prompt_tokens"] or L
            runs.append({"prompt_tokens": pt, "ttft": r["ttft"], "prefill_tps": pt / r["ttft"]})
            print(f"  prefill ~{L}: {pt} tok, ttft {r['ttft']:.3f}s -> {pt / r['ttft']:.0f} tok/s", flush=True)
        res[L] = {"prefill_tps_median": statistics.median([x["prefill_tps"] for x in runs]), "runs": runs}
    out["prefill"] = res


def test_prefix(c, args, out):
    L = args.prefix_len
    p = f"[{random.random():.9f}] " + filler(int(L * 0.75), seed=random.random())
    m1 = [{"role": "user", "content": p + "\nWhat is the first word above?"}]
    r1 = c.chat(m1, 16)
    m2 = [{"role": "user", "content": p + "\nWhat is the first word above?"}]
    r2 = c.chat(m2, 16)
    m3 = [{"role": "user", "content": p + "\nWhat is the last word above?"}]
    r3 = c.chat(m3, 16)
    out["prefix"] = {"prompt_tokens": r1["prompt_tokens"], "cold_ttft": r1["ttft"], "same_ttft": r2["ttft"],
                     "shared_prefix_ttft": r3["ttft"]}
    print(f"  prefix {r1['prompt_tokens']} tok: cold {r1['ttft']:.3f}s, identical {r2['ttft']:.3f}s, "
          f"shared-prefix {r3['ttft']:.3f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--api-key")
    ap.add_argument("--tests", default="decode,conc,prefill,prefix")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--conc-tokens", type=int, default=256)
    ap.add_argument("--conc", default="1,2,4,8,16")
    ap.add_argument("--prefill-lens", default="2000,8000,32000")
    ap.add_argument("--prefix-len", type=int, default=16000)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--extra", default='{"chat_template_kwargs":{"reasoning_effort":"%s"}}' % OFF,
                    help="JSON merged into every request body")
    ap.add_argument("--label", default="run")
    ap.add_argument("--out")
    args = ap.parse_args()
    args.conc = [int(x) for x in args.conc.split(",") if x]
    args.prefill_lens = [int(x) for x in args.prefill_lens.split(",") if x]
    c = Client(args.url, args.model, args.api_key, json.loads(args.extra) if args.extra else {})
    out = {"label": args.label, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "args": vars(args)}
    # warmup
    c.chat([{"role": "user", "content": "Say hi."}], 8)
    for t in args.tests.split(","):
        print(f"[{t}]", flush=True)
        {"decode": test_decode, "conc": test_conc, "prefill": test_prefill, "prefix": test_prefix}[t](c, args, out)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "args"}, indent=1, default=str)[:4000])


if __name__ == "__main__":
    main()
