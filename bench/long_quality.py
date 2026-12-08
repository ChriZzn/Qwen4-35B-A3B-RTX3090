"""Long-context quality of one server: log-probs of a long text (books), then 1,500-token passages of it repeated at the end (recall from far back).
long_quality.py run --url U --tokens N --out F | long_quality.py compare a.json b.json"""
import argparse, glob, json, os, sys, time, urllib.request
BINS = [0, 8192, 32768, 65536, 131072, 196608, 262144, 327680, 393216, 524288]
ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("files", nargs="*"); ap.add_argument("--url"); ap.add_argument("--tokens", type=int); ap.add_argument("--out"); a = ap.parse_args()
if a.mode == "run":
    from transformers import PreTrainedTokenizerFast
    tok = PreTrainedTokenizerFast(tokenizer_file=os.path.join(os.environ["BENCH_TOKENIZER"], "tokenizer.json")); ids = []
    for b in sorted(glob.glob(os.environ["BENCH_CORPUS"] + "/*.txt"))[3:]:
        ids += tok(open(b, errors="ignore").read()[:400000] + "\n\n", add_special_tokens=False)["input_ids"]
        if len(ids) > a.tokens: break
    L = 1500; starts = [5000, 60000, 130000, 200000] + ([261400, 300000, 360000] if a.tokens > 365000 else []) + ([400000, 450000] if a.tokens > 465000 else []); body = ids[:a.tokens - L * len(starts)]; parts = []
    for s in starts: parts.append((s, len(body))); body = body + ids[s:s + L]
    t = time.time(); req = urllib.request.Request(a.url + "/v1/completions", json.dumps({"model": "qwen4-35b-a3b", "prompt": body, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 1, "add_special_tokens": False}).encode(), {"content-type": "application/json"})
    pl = json.load(urllib.request.urlopen(req, timeout=1800))["choices"][0]["prompt_logprobs"]; lp, top = [0.0], [1]
    for i in range(1, len(body)):
        e = pl[i][str(body[i])]; lp.append(e["logprob"]); top.append(int(e.get("rank", 0) == 1))
    json.dump({"n": len(body), "parts": parts, "L": L, "lp": lp, "top": top}, open(a.out, "w")); print(f"{len(body)} tokens in {time.time() - t:.0f} s")
    first = parts[0][1]
    for lo, hi in zip(BINS, BINS[1:]):
        hi = min(hi, first)
        if hi > lo: print(f"  text {lo:6d}-{hi:6d}: NLL {-sum(lp[lo + 1:hi]) / (hi - lo - 1):.4f}  top-1 {sum(top[lo + 1:hi]) / (hi - lo - 1):.2%}")
    for s, p in parts: print(f"  repeat of {s:6d} at {p:6d} ({p - s:6d} back): NLL {-sum(lp[p + 64:p + L]) / (L - 64):.4f}  top-1 {sum(top[p + 64:p + L]) / (L - 64):.2%}")
else:
    x, y = (json.load(open(f)) for f in a.files); assert x["n"] == y["n"] and x["parts"] == y["parts"]; first = x["parts"][0][1]; R = [(f"text {lo}-{min(hi, first)}", lo + 1, min(hi, first)) for lo, hi in zip(BINS, BINS[1:]) if min(hi, first) > lo] + [("all text", 1, first), ("text from 100k on", 100000, first)] + [(f"repeat, {p - s} back", p + 64, p + x["L"]) for s, p in x["parts"]]
    for n, lo, hi in R:
        d = [u - v for u, v in zip(x["lp"][lo:hi], y["lp"][lo:hi])]; m = sum(d) / len(d); se = (sum((q - m) ** 2 for q in d) / len(d) / len(d)) ** .5
        print(f"  {n:24s} NLL {-sum(x['lp'][lo:hi]) / len(d):.4f} -> {-sum(y['lp'][lo:hi]) / len(d):.4f} ({m:+.4f} +- {se:.4f})  top-1 {sum(x['top'][lo:hi]) / len(d):.2%} -> {sum(y['top'][lo:hi]) / len(d):.2%}")
