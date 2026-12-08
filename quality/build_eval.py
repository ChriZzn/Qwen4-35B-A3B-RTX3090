#!/usr/bin/env python3
"""Build the teacher-forced eval set: token ids per sequence, 5 domains x N sequences (~1k tokens each).

  prose  windows of PG19 books (raw text)
  code   windows of Python standard-library sources (raw text)
  math   GSM8K test questions + reference solutions, chat-formatted (template of tokenizer-compat, thinking off)
  chat   UltraChat test conversations, chat-formatted
  json   synthetic JSON records as an assistant answer to a structured-output request, chat-formatted

    python build_eval.py --tokenizer-dir models/tokenizer --corpus books --out eval.jsonl
Needs: transformers (chat template), pyarrow (parquet), the datasets downloaded by --fetch (hf CLI).
"""
import argparse, glob, json, os, random, subprocess


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer-dir", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--data-dir", default=os.environ.get("BENCH_EVALDATA", "evaldata"))
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--len", type=int, default=1024)
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--book-offset", type=int, default=0, help="calibration: start at another book")
    ap.add_argument("--exclude", help="drop sequences sharing any 32-token span with this jsonl (json domain exempt)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    from transformers import PreTrainedTokenizerFast
    tok = PreTrainedTokenizerFast(tokenizer_file=os.path.join(args.tokenizer_dir, "tokenizer.json"))
    tmpl = open(os.path.join(args.tokenizer_dir, "chat_template.jinja")).read()

    def chat_ids(messages):
        text = tok.apply_chat_template(messages, chat_template=tmpl, tokenize=False,
                                       reasoning_effort="off", add_generation_prompt=False)
        return tok(text, add_special_tokens=False)["input_ids"]

    if args.fetch:
        os.makedirs(args.data_dir, exist_ok=True)
        hf = os.path.expanduser("~/.local/bin/hf")
        subprocess.run([hf, "download", "openai/gsm8k", "--repo-type", "dataset", "--include", "main/test-*",
                        "--local-dir", f"{args.data_dir}/gsm8k"], check=True)
        subprocess.run([hf, "download", "HuggingFaceH4/ultrachat_200k", "--repo-type", "dataset", "--include",
                        "data/test_sft-*", "--local-dir", f"{args.data_dir}/ultrachat"], check=True)

    import pyarrow.parquet as pq
    out = []

    # prose
    books = sorted(glob.glob(os.path.join(args.corpus, "*.txt")))
    for i in range(args.n):
        t = open(books[(i + args.book_offset) % len(books)], errors="ignore").read()
        s = rng.randrange(len(t) // 4, len(t) - args.len * 6)
        ids = tok(t[s:s + args.len * 6], add_special_tokens=False)["input_ids"][: args.len]
        out.append({"domain": "prose", "ids": ids})
    # code
    srcs = sorted(f for f in glob.glob("/usr/lib/python3*/**/*.py", recursive=True) if os.path.getsize(f) > 30000)
    rng.shuffle(srcs)
    for f in srcs[args.book_offset: args.book_offset + args.n]:
        t = open(f, errors="ignore").read()
        s = rng.randrange(0, max(1, len(t) - args.len * 5))
        ids = tok(t[s:s + args.len * 5], add_special_tokens=False)["input_ids"][: args.len]
        out.append({"domain": "code", "ids": ids, "src": f})
    # math: several GSM8K items per sequence (multi-turn) up to ~len
    g = pq.read_table(glob.glob(f"{args.data_dir}/gsm8k/main/test-*.parquet")[0]).to_pylist()
    rng.shuffle(g)
    gi = 0
    for i in range(args.n):
        msgs = []
        while True:
            q = g[gi]; gi += 1
            msgs += [{"role": "user", "content": q["question"]}, {"role": "assistant", "content": q["answer"]}]
            if len(chat_ids(msgs)) > args.len * 0.85:
                break
        out.append({"domain": "math", "ids": chat_ids(msgs)[: args.len]})
    # chat
    u = pq.read_table(glob.glob(f"{args.data_dir}/ultrachat/data/test_sft-*.parquet")[0]).to_pylist()
    rng.shuffle(u)
    k = 0
    for row in u:
        msgs = [{"role": m["role"], "content": m["content"]} for m in row["messages"]]
        ids = chat_ids(msgs)
        if len(ids) < args.len * 0.6:
            continue
        out.append({"domain": "chat", "ids": ids[: args.len]})
        k += 1
        if k >= args.n:
            break
    # json
    first = ["Anna", "Ben", "Chen", "Dara", "Elif", "Farid", "Greta", "Hugo", "Ines", "Jonas", "Kofi", "Lena"]
    depts = ["Engineering", "Sales", "Finance", "Legal", "Support", "Research"]
    for i in range(args.n):
        recs = []
        for j in range(12):
            n = rng.choice(first)
            recs.append({"id": 1000 + j, "name": f"{n} {rng.choice(['Weber', 'Rossi', 'Novak', 'Silva'])}",
                         "email": f"{n.lower()}{j}@example.com", "department": rng.choice(depts),
                         "salary": rng.randrange(40, 140) * 1000, "skills": rng.sample(
                             ["python", "sql", "go", "excel", "rust", "k8s", "negotiation", "audit"], 3),
                         "address": {"city": rng.choice(["Vienna", "Graz", "Linz", "Salzburg"]),
                                     "zip": str(rng.randrange(1000, 9999))}})
        msgs = [{"role": "user", "content": "Generate 12 fictional employee records as a JSON array with id, name, "
                 "email, department, salary, skills (3) and address {city, zip}. Output only JSON."},
                {"role": "assistant", "content": json.dumps(recs, indent=2)}]
        out.append({"domain": "json", "ids": chat_ids(msgs)[: args.len]})

    if args.exclude:
        ex = set()
        for l in open(args.exclude):
            e = json.loads(l)["ids"]
            ex.update(tuple(e[i:i + 32]) for i in range(len(e) - 31))
        before = len(out)
        out = [r for r in out if r["domain"] == "json"
               or not any(tuple(r["ids"][i:i + 32]) in ex for i in range(len(r["ids"]) - 31))]
        print(f"exclude: dropped {before - len(out)} of {before} sequences overlapping {args.exclude}")
    with open(args.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    from collections import Counter
    print(Counter(r["domain"] for r in out), sum(len(r["ids"]) for r in out), "tokens")


if __name__ == "__main__":
    main()
