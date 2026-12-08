#!/usr/bin/env python3
"""N users who each send a new request as soon as the last answer is complete (distinct unseen ~2k-token documents, 512-token
answers). Output tokens per second from the server's own counter over a window after ramp-up, requests running and waiting,
KV usage, and the time per answer. The steady counterpart of burst.py, where the last few requests run alone. Stdlib only."""
import argparse, glob, http.client, json, os, random, statistics, threading, time, urllib.parse, urllib.request

OFF = os.environ.get("BENCH_EFFORT_OFF", "off")


def metrics(url):
    out = {}
    for line in urllib.request.urlopen(url + "/metrics", timeout=30).read().decode().splitlines():
        if line.startswith(("vllm:generation_tokens_total", "vllm:num_requests_running", "vllm:num_requests_waiting{", "vllm:kv_cache_usage_perc",
                            "vllm:num_preemptions_total")):
            k = line.split("{")[0]; out[k[5:]] = out.get(k[5:], 0.0) + float(line.rsplit(" ", 1)[1])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000"); ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--corpus", default=os.environ.get("BENCH_CORPUS", "books"))
    ap.add_argument("--users", default="1,4,8,12,16"); ap.add_argument("--chars", type=int, default=8400); ap.add_argument("--gen", type=int, default=512)
    ap.add_argument("--ramp", type=float, default=20); ap.add_argument("--window", type=float, default=60)
    a = ap.parse_args()
    text = "\n".join(open(f, errors="ignore").read() for f in sorted(glob.glob(os.path.join(a.corpus, "*.txt"))))
    if len(text) <= a.chars:
        raise SystemExit(f"need more text than that: put .txt files (e.g. books) into {a.corpus}/ or set BENCH_CORPUS")
    u = urllib.parse.urlparse(a.url)
    for n in [int(x) for x in a.users.split(",")]:
        stop, times, errors = threading.Event(), [], []

        def user(i):
            rng = random.Random(1000 * n + i)  # the same documents for every server
            while not stop.is_set() and time.perf_counter() < deadline:
                s = rng.randrange(len(text) - a.chars)
                p = f"[{rng.getrandbits(32):08x}]\n{text[s:s + a.chars]}\n\n---\nSummarize the text above in detail."
                body = json.dumps({"model": a.model, "messages": [{"role": "user", "content": p}], "max_tokens": a.gen, "min_tokens": a.gen,
                                   "ignore_eos": True, "temperature": 0, "chat_template_kwargs": {"reasoning_effort": OFF}})
                t = time.perf_counter()
                try:
                    c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=600)
                    c.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"}); r = c.getresponse(); r.read()
                    (times if r.status == 200 else errors).append((time.perf_counter(), time.perf_counter() - t))
                except Exception as e:  # noqa: BLE001
                    errors.append((time.perf_counter(), repr(e))); time.sleep(1)
        # daemon threads + a deadline: if this process fails or is left alone, the load ends with it
        deadline = time.perf_counter() + 0.5 * n + a.ramp + a.window + 30
        ths = [threading.Thread(target=user, args=(i,), daemon=True) for i in range(n)]
        for t in ths:
            t.start(); time.sleep(0.5)  # staggered arrival
        time.sleep(a.ramp)
        m0, t0, run, wait, kv = metrics(a.url), time.perf_counter(), [], [], []
        while time.perf_counter() - t0 < a.window:
            time.sleep(1); m = metrics(a.url); run.append(m["num_requests_running"]); wait.append(m.get("num_requests_waiting", 0)); kv.append(m["kv_cache_usage_perc"])
        m1, t1 = metrics(a.url), time.perf_counter(); stop.set(); [t.join() for t in ths]
        d = [x for e, x in times if t0 <= e <= t1]
        print(f"  sustained {n:2d} users: {(m1['generation_tokens_total'] - m0['generation_tokens_total']) / (t1 - t0):6.1f} tok/s | running {statistics.mean(run):4.1f} "
              f"(max {max(run):.0f}) waiting {statistics.mean(wait):3.1f} | KV {statistics.mean(kv):4.0%} max {max(kv):4.0%} | per answer median "
              f"{statistics.median(d) if d else 0:5.1f} s max {max(d) if d else 0:5.1f} s (n={len(d)}) | preempted "
              f"{m1.get('num_preemptions_total', 0) - m0.get('num_preemptions_total', 0):.0f} errors {len(errors)}", flush=True)


if __name__ == "__main__":
    main()
