#!/usr/bin/env python3
"""N users send a request at the same moment (distinct unseen ~2k-token documents, forced 512-token answers): total output
tokens / wall time until the last answer is complete, plus the median and worst time per user. Unlike a decode window
this stays meaningful when the server cannot run all N at once and queues some. Stdlib only."""
import argparse, glob, http.client, json, os, random, statistics, threading, time, urllib.parse

OFF = os.environ.get("BENCH_EFFORT_OFF", "off")


def one(url, model, prompt, n, res, i, gate):
    u = urllib.parse.urlparse(url)
    c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=1200)
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": n, "min_tokens": n,
                       "ignore_eos": True, "temperature": 0, "chat_template_kwargs": {"reasoning_effort": OFF}})
    gate.wait()
    t0 = time.perf_counter()
    c.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
    r = c.getresponse()
    d = json.loads(r.read())
    res[i] = (r.status, d.get("usage", {}).get("completion_tokens", 0), time.perf_counter() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--corpus", default=os.environ.get("BENCH_CORPUS", "books"))
    ap.add_argument("--users", default="1,2,4,8,12,16")
    ap.add_argument("--chars", type=int, default=8400)
    ap.add_argument("--gen", type=int, default=512)
    ap.add_argument("--reps", type=int, default=2)
    a = ap.parse_args()
    text = "\n".join(open(f, errors="ignore").read() for f in sorted(glob.glob(os.path.join(a.corpus, "*.txt"))))
    if len(text) <= a.chars:
        raise SystemExit(f"need more text than that: put .txt files (e.g. books) into {a.corpus}/ or set BENCH_CORPUS")
    rng = random.Random(7)  # same documents in the same order for every server
    for n in [1] + [int(x) for x in a.users.split(",")]:  # the first round is a warm-up, not reported twice
        tot, med, worst = [], [], []
        for _ in range(a.reps):
            gate = threading.Event()
            res = [None] * n
            ths = []
            for i in range(n):
                s = rng.randrange(len(text) - a.chars)
                p = f"[{rng.getrandbits(32):08x}]\n{text[s:s + a.chars]}\n\n---\nSummarize the text above in detail."
                ths.append(threading.Thread(target=one, args=(a.url, a.model, p, a.gen, res, i, gate)))
            [t.start() for t in ths]
            time.sleep(0.3)
            t0 = time.perf_counter()
            gate.set()
            [t.join() for t in ths]
            wall = time.perf_counter() - t0
            bad = [r for r in res if r is None or r[0] != 200]
            if bad:
                print(f"  burst {n:2d} users: {len(bad)} FAILED {bad[:1]}", flush=True)
                continue
            tot.append(sum(r[1] for r in res) / wall)
            med.append(statistics.median(r[2] for r in res))
            worst.append(max(r[2] for r in res))
        if tot:
            print(f"  burst {n:2d} users: {statistics.mean(tot):7.1f} tok/s incl. prefill | per user median "
                  f"{statistics.mean(med):5.1f} s, last {statistics.mean(worst):5.1f} s", flush=True)


if __name__ == "__main__":
    main()
