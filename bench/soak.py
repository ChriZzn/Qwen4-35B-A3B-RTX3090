#!/usr/bin/env python3
"""Worst-case memory soak (stdlib): N concurrent 8k-token chats, one ~200k-token prompt and one prompt_logprobs
request on a 2k-token prompt, all at once; then checks /health. Exit 1 if anything failed or the server died."""
import argparse, glob, http.client, json, os, threading, time, urllib.parse
import os as _os
OFF = _os.environ.get("BENCH_EFFORT_OFF", "off")  # vLLM qwen4 template: "off"; TensorFold: "none"


def post(url, body, timeout=3600):
    u = urllib.parse.urlparse(url)
    c = http.client.HTTPConnection(u.hostname or "127.0.0.1", u.port or 80, timeout=timeout)
    c.request("POST", u.path, json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    return r.status, r.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--n", type=int, default=16)
    args = ap.parse_args()
    text = "".join(open(b, errors="ignore").read() for b in sorted(glob.glob(os.path.join(args.corpus, "*.txt")))[:12])
    chat = args.url + "/v1/chat/completions"
    jobs, res = [], {}

    def run(name, url, body):
        t0 = time.time()
        try:
            st, data = post(url, body)
            res[name] = (st, round(time.time() - t0, 1), data[:160] if st != 200 else b"")
        except Exception as e:  # noqa: BLE001
            res[name] = (-1, round(time.time() - t0, 1), repr(e)[:160].encode())

    for i in range(args.n):
        off = i * 40000
        jobs.append((f"chat8k-{i}", chat, {"model": "qwen4-35b-a3b", "max_tokens": 256, "messages": [
            {"role": "user", "content": text[off:off + 32000] + "\n\nSummarize the text above in three sentences."}],
            "chat_template_kwargs": {"reasoning_effort": OFF}}))
    jobs.append(("long200k", chat, {"model": "qwen4-35b-a3b", "max_tokens": 64, "messages": [
        {"role": "user", "content": text[:820000] + "\n\nWho is the main character of the first book?"}],
        "chat_template_kwargs": {"reasoning_effort": OFF}}))
    ids = json.loads(open(args.eval).readline())["ids"][:2048]
    jobs.append(("prompt_logprobs", args.url + "/v1/completions", {"model": "qwen4-35b-a3b", "prompt": ids, "max_tokens": 1,
                                                                   "prompt_logprobs": 20, "add_special_tokens": False}))
    th = [threading.Thread(target=run, args=j) for j in jobs]
    [t.start() for t in th]
    [t.join() for t in th]
    bad = [k for k, v in res.items() if v[0] != 200]
    for k, v in sorted(res.items()):
        print(k, v[0], f"{v[1]}s", v[2].decode(errors="ignore"))
    st, _ = (200, b"")
    try:
        u = urllib.parse.urlparse(args.url)
        c = http.client.HTTPConnection(u.hostname, u.port, timeout=30)
        c.request("GET", "/health")
        st = c.getresponse().status
    except Exception:  # noqa: BLE001
        st = -1
    print(f"soak: {len(jobs) - len(bad)}/{len(jobs)} ok, health after: {st}")
    raise SystemExit(1 if bad or st != 200 else 0)


if __name__ == "__main__":
    main()
