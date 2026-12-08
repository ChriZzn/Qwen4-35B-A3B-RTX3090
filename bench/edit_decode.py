#!/usr/bin/env python3
"""Code edit: the model gets a file and must return all of it with one small change (most of the answer copies the prompt, which favours
prompt-lookup drafting). One request at a time, files from this repository, tok/s after the first token. Stdlib only."""
import argparse, os, statistics, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fresh_decode as F

TASKS = [("needle.py", "rename the function main to run_needle everywhere"), ("vision_check.py", "add a --timeout option (default 600) and use it for the connection"),
         ("decode_check.py", "change the default of --n to 12"), ("burst.py", "rename the variable gate to start_signal everywhere"),
         ("soak.py", "add a one-line comment above every function"), ("fresh_decode.py", "change the default of --max-tokens to 768")]
ap = argparse.ArgumentParser(); ap.add_argument("--url", default="http://127.0.0.1:8000"); ap.add_argument("--model", default="qwen4-35b-a3b"); a = ap.parse_args()
here, res = os.path.dirname(os.path.abspath(__file__)), []
for i, (f, what) in enumerate([TASKS[0]] + TASKS):  # the first one is a warm-up
    src = open(os.path.join(here, f)).read()[:6000]
    c0 = F.spec_counters(a.url); n, tps = F.run(a.url, a.model, f"Return the complete file below with this change and nothing else: {what}.\n\n```python\n{src}\n```", 1500); c1 = F.spec_counters(a.url)
    if i:
        res.append(tps); print(f"  edit {f:18s} {n:5d} tok {tps:6.1f} tok/s" + (f"  {1 + (c1[1] - c0[1]) / (c1[0] - c0[0]):.2f} tok/step" if c0 and c1 and c1[0] > c0[0] else ""), flush=True)
print(f"  edit mean {statistics.mean(res):.1f}  min {min(res):.1f}  max {max(res):.1f} tok/s (n={len(res)})")
