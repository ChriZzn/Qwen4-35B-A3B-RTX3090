#!/usr/bin/env python3
"""Serving benchmark for an OpenAI-compatible server, speed by context length and concurrency plus the
cache behaviours that matter for a hybrid (Gated DeltaNet + attention) model.

Stdlib only, except the optional `tokenizers` package (exact token counts; otherwise ~4 chars/token).

Phases (--phases, comma separated):
  ctx       per context (--contexts) and concurrency (--conc): N distinct unseen documents of exactly that
            many tokens sent at once -> cold prefill (per request and aggregate); then the same prompts again
            (prefix hits) generating --gen tokens each -> decode tok/s in the window where all N generate.
            Greedy, and sampled at the card's non-thinking settings with --sampled.
  cache     prefix-cache behaviours on 8k documents:
              follow   multi-turn: turn 2 (= turn 1 + its answer + a new question) TTFT vs a cold prompt
              system   a long shared system prompt, then a different conversation with the same system prompt
              partial  same document, a different final question (shared prefix, divergent suffix)
              evict    --evict-n conversations, then the first one again
  mixed     a long cold prefill (--mixed-len) arriving while --mixed-decoders requests decode: decoder tok/s
            before/during, and the prefill's TTFT.
  think     checks that reasoning is off: the reply must carry no reasoning text.

Every number is client-side from streamed chunks; token counts per chunk come from the tokenizer applied to the
streamed text (so speculative decoding that sends several tokens per chunk is counted right).
"""
import argparse, glob, http.client, json, os, random, statistics, sys, threading, time, urllib.parse
import os as _os
OFF = _os.environ.get("BENCH_EFFORT_OFF", "off")  # vLLM qwen4 template: "off"; TensorFold: "none"

INSTR = "\n\n---\nWrite a detailed summary of the document above, section by section."
SAMPLED = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}

try:
    from tokenizers import Tokenizer  # type: ignore
except Exception:  # pragma: no cover
    Tokenizer = None


class Tok:
    def __init__(self, path):
        self.t = Tokenizer.from_file(path) if (Tokenizer and path and os.path.exists(path)) else None

    def count(self, s):
        return len(self.t.encode(s, add_special_tokens=False).ids) if self.t else max(1, len(s) // 4)


class Corpus:
    def __init__(self, d, tok):
        files = sorted(glob.glob(os.path.join(d, "*.txt")))
        if not files:
            sys.exit(f"no corpus in {d}")
        self.docs = [open(f, errors="ignore").read() for f in files]
        self.tok = tok

    def doc(self, tokens, seed):
        """A distinct text of ~`tokens` tokens (+-1%): a random window of a random book, a nonce first."""
        rng = random.Random(seed)
        text = self.docs[rng.randrange(len(self.docs))]
        chars = int(tokens * 4.2)
        start = rng.randrange(0, max(1, len(text) - chars - 1))
        head = f"[doc {seed:08x}]\n"
        body = text[start:start + chars]
        for _ in range(6):
            body = text[start:start + chars]
            n = self.tok.count(head + body)
            if abs(n - tokens) <= max(8, tokens // 100):
                break
            chars = max(100, int(chars * tokens / max(n, 1)))
            if start + chars > len(text):  # book too short: wrap with another book
                text = text + "\n\n" + self.docs[(rng.randrange(len(self.docs)))]
        return head + body


class Client:
    def __init__(self, url, model, extra, api_key=None, tok=None):
        u = urllib.parse.urlparse(url)
        self.host, self.port, self.base = u.hostname or "127.0.0.1", u.port or 80, u.path.rstrip("/")
        self.model, self.extra, self.key, self.tok = model, extra, api_key, tok

    def stream(self, messages, max_tokens, sampling=None, force_len=False, rec=None):
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "stream": True,
                "stream_options": {"include_usage": True}}
        body.update(sampling or {"temperature": 0.0})
        if force_len:
            body.update({"min_tokens": max_tokens, "ignore_eos": True})
        body.update(self.extra)
        hdr = {"Content-Type": "application/json"}
        if self.key:
            hdr["Authorization"] = f"Bearer {self.key}"
        rec = rec if rec is not None else {}
        rec.update(points=[], text="", reasoning="", usage=None)
        conn = http.client.HTTPConnection(self.host, self.port, timeout=7200)
        rec["t0"] = time.perf_counter()
        conn.request("POST", self.base + "/chat/completions", json.dumps(body), hdr)
        r = conn.getresponse()
        if r.status != 200:
            rec["error"] = f"HTTP {r.status}: {r.read()[:300]!r}"
            return rec
        pieces = []
        while True:
            line = r.readline()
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
                rec["usage"] = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                c = d.get("content") or ""
                rs = d.get("reasoning_content") or d.get("reasoning") or ""
                if c or rs:
                    pieces.append((time.perf_counter(), c + rs))
                    rec["text"] += c
                    rec["reasoning"] += rs
        conn.close()
        rec["t_end"] = time.perf_counter()
        # cumulative token counts at each chunk
        acc, pts = "", []
        for t, p in pieces:
            acc += p
            pts.append((t, self.tok.count(acc) if self.tok else len(pts) + 1))
        if rec["usage"] and pts:  # rescale to the server's exact count
            exact = rec["usage"].get("completion_tokens") or pts[-1][1]
            if pts[-1][1]:
                k = exact / pts[-1][1]
                pts = [(t, n * k) for t, n in pts]
        rec["points"] = pts
        rec["ttft"] = pts[0][0] - rec["t0"] if pts else None
        return rec


def rate_in_window(rec, w0, w1):
    """Tokens a request produced inside [w0, w1] / (w1 - w0)."""
    pts = rec["points"]
    def at(t):
        n = 0
        for tt, c in pts:
            if tt <= t:
                n = c
            else:
                break
        return n
    return (at(w1) - at(w0)) / (w1 - w0) if w1 > w0 else None


def run_parallel(fns):
    ths = [threading.Thread(target=f) for f in fns]
    for t in ths:
        t.start()
    for t in ths:
        t.join()


def phase_ctx(cl, corpus, args, out):
    res = out.setdefault("ctx", {})
    for L in args.contexts:
        for n in args.conc:
            for mode in (["greedy", "sampled"] if args.sampled else ["greedy"]):
                key = f"{L}x{n}:{mode}"
                samp = SAMPLED if mode == "sampled" else None
                # warm the shape once (kernels, graphs)
                warm = [corpus.doc(L - 96 - L // 100, random.getrandbits(32)) + INSTR for _ in range(n)]
                run_parallel([lambda p=p: cl.stream([{"role": "user", "content": p}], 1) for p in warm])
                prompts = [corpus.doc(L - 96 - L // 100, random.getrandbits(32)) + INSTR for _ in range(n)]
                # cold prefill
                recs = [{} for _ in range(n)]
                run_parallel([lambda i=i: cl.stream([{"role": "user", "content": prompts[i]}], 1, samp, rec=recs[i])
                              for i in range(n)])
                errs = [r.get("error") for r in recs if r.get("error")]
                if errs:
                    res[key] = {"error": errs[0]}
                    print(f"  {key}: ERROR {errs[0]}", flush=True)
                    continue
                pt = [(r["usage"] or {}).get("prompt_tokens") or L for r in recs]
                per_req = [p / r["ttft"] for p, r in zip(pt, recs)]
                agg = sum(pt) / max(r["ttft"] for r in recs)
                # decode on prefix hits, repeated
                dec_runs = []
                for rep in range(args.reps):
                    drecs = [{} for _ in range(n)]
                    run_parallel([lambda i=i: cl.stream([{"role": "user", "content": prompts[i]}], args.gen, samp,
                                                        force_len=args.force_len, rec=drecs[i]) for i in range(n)])
                    w0 = max(r["points"][0][0] for r in drecs if r["points"])
                    w1 = min(r["points"][-1][0] for r in drecs if r["points"])
                    rates = [rate_in_window(r, w0, w1) for r in drecs]
                    rates = [x for x in rates if x]
                    dec_runs.append({"per_req": statistics.median(rates) if rates else None,
                                     "aggregate": sum(rates) if rates else None,
                                     "hit_ttft": statistics.median([r["ttft"] for r in drecs]),
                                     "gen_tokens": [round(r["points"][-1][1]) if r["points"] else 0 for r in drecs],
                                     "window_s": w1 - w0})
                med = lambda k: statistics.median([d[k] for d in dec_runs if d[k] is not None]) if any(
                    d[k] is not None for d in dec_runs) else None
                res[key] = {"prompt_tokens": pt, "prefill_per_req": statistics.median(per_req), "prefill_agg": agg,
                            "decode_per_req": med("per_req"), "decode_agg": med("aggregate"),
                            "hit_ttft": med("hit_ttft"), "runs": dec_runs}
                r_ = res[key]
                print(f"  {key}: prefill {r_['prefill_per_req']:.0f}/req {agg:.0f} agg tok/s | decode "
                      f"{(r_['decode_per_req'] or 0):.1f}/req {(r_['decode_agg'] or 0):.1f} agg tok/s | hit ttft "
                      f"{r_['hit_ttft']:.3f}s | gen {dec_runs[-1]['gen_tokens']}", flush=True)


def phase_cache(cl, corpus, args, out):
    res = out.setdefault("cache", {})
    L = args.cache_len
    q1, q2 = "What is the main topic of the document above?", "Name three characters or entities mentioned."
    # follow-up
    doc = corpus.doc(L, random.getrandbits(32))
    m = [{"role": "user", "content": doc + "\n\n" + q1}]
    r1 = cl.stream(m, 128)
    m2 = m + [{"role": "assistant", "content": r1["text"]}, {"role": "user", "content": q2}]
    r2 = cl.stream(m2, 64)
    cold = cl.stream([{"role": "user", "content": corpus.doc(L, random.getrandbits(32)) + "\n\n" + q1}], 16)
    res["follow"] = {"cold_ttft": r1["ttft"], "turn2_ttft": r2["ttft"], "ref_cold_ttft": cold["ttft"]}
    # shared system prompt
    sysp = "You are a meticulous literary assistant. Reference material follows.\n\n" + corpus.doc(
        L, random.getrandbits(32))
    a = cl.stream([{"role": "system", "content": sysp}, {"role": "user", "content": q1}], 16)
    b = cl.stream([{"role": "system", "content": sysp}, {"role": "user", "content": "Summarize it in one line."}], 16)
    res["system"] = {"first_ttft": a["ttft"], "second_conv_ttft": b["ttft"]}
    # partial prefix (same doc, different question)
    doc = corpus.doc(L, random.getrandbits(32))
    a = cl.stream([{"role": "user", "content": doc + "\n\n" + q1}], 16)
    b = cl.stream([{"role": "user", "content": doc + "\n\n" + q2}], 16)
    res["partial"] = {"first_ttft": a["ttft"], "partial_hit_ttft": b["ttft"]}
    # eviction: N conversations, then the first again
    docs = [corpus.doc(L // 2, random.getrandbits(32)) for _ in range(args.evict_n)]
    first = None
    for i, d in enumerate(docs):
        r = cl.stream([{"role": "user", "content": d + "\n\n" + q1}], 8)
        if i == 0:
            first = r["ttft"]
    again = cl.stream([{"role": "user", "content": docs[0] + "\n\n" + q1}], 8)
    last_again = cl.stream([{"role": "user", "content": docs[-1] + "\n\n" + q1}], 8)
    res["evict"] = {"n": args.evict_n, "tokens_each": L // 2, "first_cold_ttft": first,
                    "first_again_ttft": again["ttft"], "last_again_ttft": last_again["ttft"]}
    for k, v in res.items():
        print(f"  cache {k}: " + ", ".join(f"{a}={b:.3f}" if isinstance(b, float) else f"{a}={b}" for a, b in v.items()),
              flush=True)


def phase_mixed(cl, corpus, args, out):
    n = args.mixed_decoders
    recs = [{} for _ in range(n)]
    prompts = [corpus.doc(2000, random.getrandbits(32)) + INSTR for _ in range(n)]
    big = corpus.doc(args.mixed_len - 96, random.getrandbits(32)) + INSTR
    brec = {}
    def late():
        time.sleep(args.mixed_delay)
        cl.stream([{"role": "user", "content": big}], 1, rec=brec)
    run_parallel([lambda i=i: cl.stream([{"role": "user", "content": prompts[i]}], args.mixed_gen,
                                        force_len=args.force_len, rec=recs[i]) for i in range(n)] + [late])
    t_big0, t_big1 = brec["t0"], brec["t0"] + (brec["ttft"] or 0)
    alive = [r for r in recs if r["points"] and r["points"][-1][0] > t_big1]
    before = [rate_in_window(r, t_big0 - 3.0, t_big0) for r in alive]
    during = [rate_in_window(r, t_big0, t_big1) for r in alive]
    pt = (brec.get("usage") or {}).get("prompt_tokens") or args.mixed_len
    out["mixed"] = {"decoders": n, "alive_through_prefill": len(alive), "prefill_tokens": pt, "prefill_ttft": brec["ttft"],
                    "prefill_tps": pt / brec["ttft"] if brec["ttft"] else None,
                    "decoder_tps_before": [round(x or 0, 1) for x in before],
                    "decoder_tps_during": [round(x or 0, 1) for x in during]}
    print(f"  mixed: {pt} tok prefill in {brec['ttft']:.2f}s ({out['mixed']['prefill_tps']:.0f} tok/s); decoders "
          f"before {out['mixed']['decoder_tps_before']} during {out['mixed']['decoder_tps_during']}", flush=True)


def phase_think(cl, corpus, args, out):
    r = cl.stream([{"role": "user", "content": "How long is a train trip from 9:40 to 13:05?"}], 256)
    out["think"] = {"reasoning_chars": len(r["reasoning"]), "has_think_tag": "<think>" in r["text"],
                    "answer": r["text"][:200], "error": r.get("error")}
    print(f"  think: reasoning chars {len(r['reasoning'])}, <think> in text: {'<think>' in r['text']}, "
          f"answer: {r['text'][:120]!r}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--api-key")
    ap.add_argument("--tokenizer", default=os.path.join(os.environ.get("BENCH_TOKENIZER", "models/tokenizer"), "tokenizer.json"))
    ap.add_argument("--corpus", default=os.environ.get("BENCH_CORPUS", "books"))
    ap.add_argument("--phases", default="think,ctx,cache,mixed")
    ap.add_argument("--contexts", default="8192,32768")
    ap.add_argument("--conc", default="1,6")
    ap.add_argument("--gen", type=int, default=512)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--sampled", action="store_true")
    ap.add_argument("--force-len", action="store_true", help="send min_tokens/ignore_eos")
    ap.add_argument("--cache-len", type=int, default=8192)
    ap.add_argument("--evict-n", type=int, default=12)
    ap.add_argument("--mixed-len", type=int, default=32768)
    ap.add_argument("--mixed-decoders", type=int, default=3)
    ap.add_argument("--mixed-delay", type=float, default=5.0)
    ap.add_argument("--mixed-gen", type=int, default=3000)
    ap.add_argument("--extra", default='{"chat_template_kwargs":{"reasoning_effort":"%s"}}' % OFF)
    ap.add_argument("--label", default="run")
    ap.add_argument("--out")
    args = ap.parse_args()
    args.contexts = [int(x) for x in args.contexts.split(",") if x]
    args.conc = [int(x) for x in args.conc.split(",") if x]
    tok = Tok(args.tokenizer)
    if not tok.t:
        print("warning: no tokenizer, ~4 chars/token estimates", file=sys.stderr)
    corpus = Corpus(args.corpus, tok)
    cl = Client(args.url, args.model, json.loads(args.extra) if args.extra else {}, args.api_key, tok)
    out = {"label": args.label, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
           "args": {k: v for k, v in vars(args).items()}}
    cl.stream([{"role": "user", "content": "Say hi."}], 8)
    for ph in args.phases.split(","):
        print(f"[{ph}]", flush=True)
        {"ctx": phase_ctx, "cache": phase_cache, "mixed": phase_mixed, "think": phase_think}[ph](cl, corpus, args, out)
        if args.out:
            json.dump(out, open(args.out, "w"), indent=1, default=str)
    print("done")


if __name__ == "__main__":
    main()
