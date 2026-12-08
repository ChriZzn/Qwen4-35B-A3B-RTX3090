#!/usr/bin/env python3
"""Engine-neutral generation quality: greedy continuations of the same eval prompts, judged by the BF16 reference.

  gen   : 16 prompts (512 tokens, eval.jsonl spread over domains) -> 256 greedy tokens each, from a llama.cpp server
          (--api llamacpp: native /completion with token-id prompts) or an OpenAI-style vLLM server (--api openai).
  judge : after quality/ref_logits.py scored --work/seqs.jsonl: share of generated tokens that are the BF16 top-1, and
          their mean BF16 NLL. Higher agreement / lower NLL = closer to the original model's own choices.

    python gen_judge.py gen --api llamacpp --url http://127.0.0.1:8000 --data eval.jsonl --work DIR
    python ref_logits.py --model BF16 --data DIR/seqs.jsonl --out DIR/ref.pt
    python gen_judge.py judge --work DIR
"""
import argparse, http.client, json, os, urllib.parse

_TOK = None  # tokenizer for --api openai-text


def post(url, body, timeout=1800):
    u = urllib.parse.urlparse(url)
    c = http.client.HTTPConnection(u.hostname or "127.0.0.1", u.port or 80, timeout=timeout)
    c.request("POST", u.path, json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    data = r.read()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {data[:300]!r}")
    return json.loads(data)


def gen_one(args, ids):
    base = args.url.rstrip("/")
    if args.api == "llamacpp":
        r = post(base + "/completion", {"prompt": ids, "n_predict": args.gen, "temperature": 0, "top_k": 1,
                                        "ignore_eos": True, "return_tokens": True, "cache_prompt": False})
        return [int(t) for t in r["tokens"]][: args.gen]
    if args.api == "openai-text":  # servers without logprobs/token ids: re-tokenize the returned text
        global _TOK
        if _TOK is None:
            from transformers import AutoTokenizer
            _TOK = AutoTokenizer.from_pretrained(os.environ.get("BENCH_TOKENIZER", "models/tokenizer"))
        body = {"model": args.model, "max_tokens": args.gen, "temperature": 0, "ignore_eos": True}
        try:
            r = post(base + "/v1/completions", {**body, "prompt": ids})
        except RuntimeError:
            r = post(base + "/v1/completions", {**body, "prompt": _TOK.decode(ids)})
        return _TOK(r["choices"][0]["text"], add_special_tokens=False)["input_ids"][: args.gen]
    r = post(base + "/v1/completions", {"model": args.model, "prompt": ids, "max_tokens": args.gen, "temperature": 0,
                                        "logprobs": 1, "return_tokens_as_token_ids": True,
                                        "add_special_tokens": False, "ignore_eos": True})
    return [int(t.split(":", 1)[1]) for t in r["choices"][0]["logprobs"]["tokens"]]


MORE = {  # --prompt-set more: 96 prompts, none shared with fresh_decode.py
    "prose": ["Explain {} to a curious teenager.", "Write a magazine feature about {}.", "Discuss common misconceptions about {}."],
    "code": ["Implement {} in Rust, with tests.", "Implement {} in TypeScript and explain the design.", "Write a C++ class for {} and a small benchmark."],
    "json": ["Output only a JSON Schema for a dataset of {}.", "Output only a JSON object mapping 20 ids to {} with nested details.",
             "Output only newline-delimited JSON: 25 change events about {}."],
    "agentic": ["Write a blameless postmortem for this incident: {}.", "Write a monitoring plan with alert rules to catch: {}.",
                "Write a bash script that diagnoses this problem and explain each step: {}."],
}


def gen_chat(args):
    """--api chat: the 32 prompts of fresh_decode.py through /v1/chat/completions (greedy, thinking off), for servers
    without raw completions. Prompt ids come from the model's own template; the server's prompt token count must match."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import fresh_decode as fd
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.environ.get("BENCH_TOKENIZER", "models/tokenizer"))
    os.makedirs(args.work, exist_ok=True)
    meta, mismatch = [], 0
    with open(os.path.join(args.work, "seqs.jsonl"), "w") as f:
        for kind, (topics, base) in fd.KINDS.items():
            for tpl, t in [(x, t) for x in (MORE[kind] if args.prompt_set == "more" else [base]) for t in topics]:
                msg = [{"role": "user", "content": tpl.format(t)}]
                text = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, reasoning_effort="off")
                p = tok(text, add_special_tokens=False)["input_ids"]
                r = post(args.url.rstrip("/") + "/v1/chat/completions", {
                    "model": args.model, "messages": msg, "max_tokens": args.gen, "temperature": 0,
                    "chat_template_kwargs": {"reasoning_effort": fd.OFF}})
                mismatch += r["usage"]["prompt_tokens"] != len(p)
                g = tok(r["choices"][0]["message"]["content"], add_special_tokens=False)["input_ids"][: args.gen]
                f.write(json.dumps({"domain": kind, "ids": p + g}) + "\n")
                meta.append({"prompt_len": len(p), "gen": g})
    json.dump(meta, open(os.path.join(args.work, "meta.json"), "w"))
    print(f"chat: {len(meta)} answers, {sum(len(m['gen']) for m in meta)} tokens, prompt-length mismatches {mismatch}")


def gen(args):
    if args.api == "chat":
        return gen_chat(args)
    rows = [json.loads(l) for l in open(args.data)]
    rows = sorted(rows, key=lambda r: r["domain"])[:: max(1, len(rows) // args.n)][: args.n]
    os.makedirs(args.work, exist_ok=True)
    meta = []
    with open(os.path.join(args.work, "seqs.jsonl"), "w") as f:
        for r in rows:
            p = r["ids"][: args.prompt_len]
            g = gen_one(args, p)
            f.write(json.dumps({"domain": r["domain"], "ids": p + g}) + "\n")
            meta.append({"prompt_len": len(p), "gen": g})
            print(r["domain"], len(g), "tokens", flush=True)
    json.dump(meta, open(os.path.join(args.work, "meta.json"), "w"))


def judge(args):
    import torch
    ref = torch.load(os.path.join(args.work, "ref.pt"))
    meta = json.load(open(os.path.join(args.work, "meta.json")))
    n = top1 = 0
    nll = 0.0
    per = {}
    for s, m, line in zip(ref["seqs"], meta, open(os.path.join(args.work, "seqs.jsonl"))):
        dom = json.loads(line)["domain"]
        L = m["prompt_len"]
        for i, t in enumerate(m["gen"]):
            pos = L + i - 1
            ok = int(t == int(s["top_ids"][pos, 0]))
            ll = float(s["nll"][pos])
            n += 1; top1 += ok; nll += ll
            d = per.setdefault(dom, [0, 0, 0.0]); d[0] += 1; d[1] += ok; d[2] += ll
    print(f"{n} generated tokens: BF16 top-1 agreement {top1 / n:.4f}, mean BF16 NLL {nll / n:.4f}")
    for dom, (c, k, l) in sorted(per.items()):
        print(f"  {dom:6s} {k / c:.4f} {l / c:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["gen", "judge"])
    ap.add_argument("--api", choices=["llamacpp", "openai", "openai-text", "chat"], default="openai")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--data")
    ap.add_argument("--work", required=True)
    ap.add_argument("--prompt-set", choices=["fresh", "more"], default="fresh", help="--api chat only")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--prompt-len", type=int, default=512)
    ap.add_argument("--gen", type=int, default=256)
    args = ap.parse_args()
    gen(args) if args.mode == "gen" else judge(args)


if __name__ == "__main__":
    main()
