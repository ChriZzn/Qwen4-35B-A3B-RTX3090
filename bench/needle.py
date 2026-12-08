#!/usr/bin/env python3
"""Long-context retrieval check (stdlib only): hides a passphrase at several depths of a long book-text prompt and
asks for it back. Reports prompt tokens, time to first token (prefill speed), decode speed and whether it was found.

    python needle.py --corpus books --tokens 250000 [--depths 0.1,0.5,0.9]
"""
import argparse, glob, http.client, json, os, random, time, urllib.parse
import os as _os
OFF = _os.environ.get("BENCH_EFFORT_OFF", "off")  # vLLM qwen4 template: "off"; TensorFold: "none"


def stream(url, body):
    u = urllib.parse.urlparse(url)
    c = http.client.HTTPConnection(u.hostname or "127.0.0.1", u.port or 80, timeout=7200)
    c.request("POST", u.path, json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {r.read()[:300]!r}")
    t0 = time.time(); first = None; text = ""; usage = None; n = 0
    for line in r:
        line = line.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        d = json.loads(line[6:])
        if d.get("usage"):
            usage = d["usage"]
        for ch in d.get("choices", []):
            piece = (ch.get("delta") or {}).get("content") or ""
            if piece:
                if first is None:
                    first = time.time()
                text += piece; n += 1
    return text, usage, (first or time.time()) - t0, time.time() - (first or time.time())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--tokens", type=int, default=250000, help="approximate prompt length")
    ap.add_argument("--chars-per-token", type=float, default=4.1)
    ap.add_argument("--depths", default="0.1,0.5,0.9")
    args = ap.parse_args()
    books = sorted(glob.glob(os.path.join(args.corpus, "*.txt")))
    text = ""
    for b in books:
        text += open(b, errors="ignore").read() + "\n\n"
        if len(text) > args.tokens * args.chars_per_token:
            break
    text = text[: int(args.tokens * args.chars_per_token)]
    rng = random.Random(7)
    ok = 0
    depths = [float(x) for x in args.depths.split(",")]
    for d in depths:
        code = f"{rng.choice(['amber', 'cobalt', 'violet', 'scarlet'])}-{rng.randrange(1000, 9999)}-{rng.choice(['falcon', 'otter', 'lynx', 'heron'])}"
        pos = int(len(text) * d)
        pos = text.rfind("\n", 0, pos) + 1 or pos
        doc = text[:pos] + f"\nThe secret passphrase is {code}. Remember it.\n" + text[pos:]
        msgs = [{"role": "user", "content": doc + "\n\nWhat is the secret passphrase mentioned in the text above? "
                 "Answer with the passphrase only."}]
        out, usage, ttft, dec = stream(args.url.rstrip("/") + "/chat/completions",
                                       {"model": args.model, "messages": msgs, "max_tokens": 40, "temperature": 0,
                                        "stream": True, "stream_options": {"include_usage": True},
                                        "chat_template_kwargs": {"reasoning_effort": OFF}})
        pt = (usage or {}).get("prompt_tokens", 0)
        found = code in out
        ok += found
        print(f"depth {d:.2f}: prompt {pt} tok, ttft {ttft:.1f}s ({pt / max(ttft, 1e-9):.0f} tok/s), "
              f"{'FOUND' if found else 'MISSED'} -> {out.strip()[:60]!r}", flush=True)
    print(f"needle: {ok}/{len(depths)} found")


if __name__ == "__main__":
    main()
