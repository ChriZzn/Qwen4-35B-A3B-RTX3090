"""Shared client of lookup.py, gsm8k.py and endurance.py (books from BENCH_CORPUS)."""
import glob, http.client, json, os, random, urllib.parse
def chat(url, msgs, max_tokens, abort_after=None, **kw):
    """Streams one answer; returns (text, usage). abort_after: close the connection after that many pieces (returns None, None)."""
    u = urllib.parse.urlparse(url); c = http.client.HTTPConnection(u.hostname, u.port, timeout=1500)
    b = {"model": "qwen4-35b-a3b", "messages": msgs, "max_tokens": max_tokens, "temperature": 0, "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": {"reasoning_effort": "off"}, **kw}
    c.request("POST", "/v1/chat/completions", json.dumps(b), {"Content-Type": "application/json"}); r = c.getresponse()
    if r.status != 200: raise RuntimeError(f"HTTP {r.status} {r.read()[:200]!r}")
    t, usage, n = "", {}, 0
    for l in r:
        if not l.startswith(b"data: {"): continue
        d = json.loads(l[6:]); usage = d.get("usage") or usage
        if "error" in d: raise RuntimeError(str(d["error"])[:200])
        for ch in d.get("choices", []): t += (ch.get("delta") or {}).get("content") or ""; n += 1
        if abort_after and n >= abort_after: c.close(); return None, None
    c.close()
    if not usage: raise RuntimeError("stream ended without usage")
    return t, usage
def corpus(): return "\n\n".join(open(f, errors="ignore").read() for f in sorted(glob.glob(os.environ["BENCH_CORPUS"] + "/*.txt")))
def metric(url, name):
    u = urllib.parse.urlparse(url); c = http.client.HTTPConnection(u.hostname, u.port, timeout=30); c.request("GET", "/metrics"); s = c.getresponse().read().decode(); return sum(float(l.split()[-1]) for l in s.splitlines() if l.startswith(name))
