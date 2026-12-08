#!/usr/bin/env python3
"""What could a draft length chosen per step gain? Records the accepted drafts of every decode step (tokens per streamed chunk) on
the benchmark prompts, then replays rules on them: fixed K, K from the recent acceptance (known two steps late, as with async
scheduling), and the bound of knowing each step's acceptance in advance. Step time: 8.88 ms at K=4, 0.35 ms per draft token (measured)."""
import http.client, json, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import fresh_decode as F

T4, PER = 8.88, 0.35


def record(prompt):
    c = http.client.HTTPConnection("127.0.0.1", 8000, timeout=600)
    c.request("POST", "/v1/chat/completions", json.dumps({"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": prompt}], "max_tokens": 512,
              "temperature": 0, "stream": True, "return_token_ids": True, "chat_template_kwargs": {"reasoning_effort": "off"}}), {"Content-Type": "application/json"})
    out = []
    for raw in c.getresponse():
        if raw.startswith(b"data: {"):
            for ch in json.loads(raw[6:]).get("choices") or []:
                if ch.get("token_ids"):
                    out.append(len(ch["token_ids"]))
    return out[1:]  # the first chunk is the prefill's token


def rate(seqs, rule):
    tok = ms = 0.0
    for s in seqs:
        ema = 2.0
        for i, n in enumerate(s):
            if i >= 2:
                a = s[i - 2] - 1; ema += rule[1] * (min(a, 4) - ema) if rule[0] == "ema" else 0
            acc = min(n - 1, 4)
            k = rule[1] if rule[0] == "fixed" else max(1, acc) if rule[0] == "oracle" else (2 if ema < rule[2] else 3 if ema < rule[3] else 4)
            tok += 1 + min(acc, k); ms += T4 - PER * (4 - k)
    return tok / ms * 1e3


data = {k: [record(tpl.format(topics[i])) for i in range(8)] for k, (topics, tpl) in F.KINDS.items()}
for k, seqs in data.items():
    flat = [n for s in seqs for n in s]; merged = sum(n > 5 for n in flat)
    hist = [sum(n - 1 == j for n in flat) / len(flat) for j in range(5)]
    print(f"{k}: {len(flat)} steps, {sum(flat) / len(flat):.2f} tok/step, accepted 0-4: " + " ".join(f"{h:.0%}" for h in hist) + f", merged chunks {merged}")
rules = {"K=4 (live)": ("fixed", 4), "K=3": ("fixed", 3), "K=2": ("fixed", 2)}
rules |= {f"recent a={a} <{x}:2 <{y}:3": ("ema", a, x, y) for a in (0.1, 0.25) for x, y in ((0.6, 1.2), (0.9, 1.5), (1.0, 2.0))}
rules["known in advance (bound)"] = ("oracle",)
base = {k: rate(s, ("fixed", 4)) for k, s in data.items()}
for name, r in rules.items():
    print(f"{name:28s} " + "  ".join(f"{k} {rate(s, r):5.0f} ({rate(s, r) / base[k] - 1:+.1%})" for k, s in data.items()))
