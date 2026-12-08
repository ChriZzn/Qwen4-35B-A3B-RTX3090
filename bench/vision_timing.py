#!/usr/bin/env python3
"""Image request latency by size (two repeats each): shows preprocessing/encoder cost and prefix-cache reuse."""
import sys, time
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import vision_check as v

url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000/v1/chat/completions"
for w, h in [(512, 512), (1024, 768), (1560, 1040), (2000, 1500)]:
    img = v.png(w, h, [(w // 8, h // 8, w // 2, h // 2, (30, 60, 200)), (w // 2 + 20, h // 3, w - 20, h - 20, (240, 200, 20))])
    for rep in range(2):
        a, dt, u = v.ask(url, "qwen4-35b-a3b", [img], "Name the two colours, comma separated.", 20)
        print(f"{w}x{h} rep{rep}: {dt:.2f}s prompt {u.get('prompt_tokens')} tok {a.strip()[:30]!r}")
