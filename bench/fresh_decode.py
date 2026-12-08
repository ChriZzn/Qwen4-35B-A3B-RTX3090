#!/usr/bin/env python3
"""Single-request decode speed on prompts the server has never seen, after a warm-up (stdlib only).

Every prompt is used once. The first --warm rounds (all four kinds) are discarded, the rest are measured: kernel
compilation, graph capture and draft calibration are done by then, and nothing can be copied from an earlier answer to
the same question. Same prompts in the same order for every engine. tok/s = (tokens - 1) / (last - first token time),
tokens from the server's usage. A second pass over the measured prompts (--again) shows what repetition adds."""
import argparse, http.client, json, os, statistics, time, urllib.parse

OFF = os.environ.get("BENCH_EFFORT_OFF", "off")
PROSE = ["the history of lighthouses", "how glaciers shape valleys", "the trade in medieval spices", "why cities flood",
         "the daily life of beekeepers", "how bridges fail", "the invention of paper", "deep-sea exploration"]
CODE = ["an LRU cache with TTL", "a token-bucket rate limiter", "a CSV parser with quoting", "an interval tree",
        "a retrying HTTP client", "a topological sorter with cycle reports", "a trie with prefix search", "a job scheduler"]
JSON_ = ["library books", "weather stations", "restaurant orders", "train departures", "laboratory samples",
         "museum exhibits", "satellite passes", "hotel bookings"]
AGENT = ["disk full on a database host", "TLS certificate expiry", "a memory leak in a worker", "DNS resolution failures",
         "a stuck deployment", "replication lag", "high p99 latency", "a failing nightly backup"]
GERMAN = ["die Geschichte der Donau", "Datenschutz im Krankenhaus", "den Bau von Alpentunneln", "die Wiener Kaffeehauskultur",
          "Energiesparen im Altbau", "die Ausbildung von Lawinenhunden", "Mieterrechte", "den Weinbau in der Wachau"]
KINDS = {
    "prose": (PROSE, "Write a detailed essay about {}."),
    "code": (CODE, "Write a complete, typed Python module implementing {}, with docstrings and unit tests."),
    "json": (JSON_, "Output only a JSON array with 30 realistic records about {}; each record has 6 fields."),
    "agentic": (AGENT, "Write a step-by-step runbook with shell commands for this incident: {}."),
}
if os.environ.get("BENCH_GERMAN") == "1":  # off by default: keeps the published four-kind runs comparable
    KINDS["german"] = (GERMAN, "Schreibe einen ausführlichen Artikel über {}.")


def run(url, model, prompt, n):
    u = urllib.parse.urlparse(url)
    c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=600)
    c.request("POST", "/v1/chat/completions", json.dumps({
        "model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": n, "temperature": 0,
        "stream": True, "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"reasoning_effort": OFF}}), {"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {r.read()[:200]!r}")
    first = last = None
    tokens = 0
    for raw in r:
        if not raw.startswith(b"data: ") or raw.strip() == b"data: [DONE]":
            continue
        d = json.loads(raw[6:])
        if d.get("usage"):
            tokens = d["usage"]["completion_tokens"]
        for ch in d.get("choices") or []:
            dl = ch.get("delta") or {}
            if dl.get("content") or dl.get("reasoning_content") or dl.get("reasoning"):
                last = time.perf_counter()
                first = first or last
    return tokens, (tokens - 1) / (last - first)


def spec_counters(url):
    """(draft steps, accepted draft tokens) from a vLLM /metrics page; None elsewhere."""
    u = urllib.parse.urlparse(url)
    try:
        c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=20)
        c.request("GET", "/metrics")
        t = c.getresponse().read().decode(errors="ignore")
        val = [sum(float(l.rsplit(" ", 1)[1]) for l in t.splitlines() if l.startswith(f"vllm:spec_decode_num_{k}_total{{"))
               for k in ("drafts", "accepted_tokens")]
        return val if val[0] else None
    except OSError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--again", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    res = {}
    for phase in ["fresh"] + (["again"] if a.again else []):
        rates = {k: [] for k in KINDS}
        steps = {k: [0.0, 0.0] for k in KINDS}
        for i in range(0 if phase == "fresh" else a.warm, 8):
            for k, (topics, tpl) in KINDS.items():
                c0 = spec_counters(a.url)
                n, tps = run(a.url, a.model, tpl.format(topics[i]), a.max_tokens)
                if i >= a.warm:
                    rates[k].append(tps)
                    c1 = spec_counters(a.url)
                    if c0 and c1:
                        steps[k][0] += c1[0] - c0[0]
                        steps[k][1] += c1[1] - c0[1]
                elif phase == "fresh":
                    print(f"  warm-up {i} {k}: {n} tok {tps:.1f} tok/s", flush=True)
        for k, v in rates.items():
            print(f"  {phase} {k:8s} mean {statistics.mean(v):6.1f}  min {min(v):6.1f}  max {max(v):6.1f} tok/s (n={len(v)})"
                  + (f"  {1 + steps[k][1] / steps[k][0]:.2f} tok/step" if steps[k][0] else ""), flush=True)
        res[phase] = rates
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
