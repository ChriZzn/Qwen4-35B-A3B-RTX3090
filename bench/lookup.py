"""Lookups in realistic long texts: 12 texts (server inventory, application log, network scan, source code; 40k, 110k and 220k tokens), 20 questions each, one exact value per question, default thinking level. SIZES and KINDS select others.
lookup.py run <url> <out.json> [texts] | lookup.py compare <a.json> <b.json>   (needs transformers for the length, BENCH_TOKENIZER; code: the Python standard library)"""
import glob, json, math, os, random, re, sys, threading, time; sys.path.insert(0, __file__.rsplit("/", 1)[0]); from rel_common import *
A = "atlas beacon canyon dorado everest fjord glacier horizon island jupiter kestrel lumen mercury nimbus orchid pioneer quasar ridge summit thunder ursa vertex walnut yukon zenith".split(); B = "api auth billing cache catalog cron gateway indexer ingest ledger mailer metrics orders payments queue reports scheduler search sessions webhook".split()
ip = lambda r: f"10.{r.randrange(1, 250)}.{r.randrange(1, 250)}.{r.randrange(2, 250)}"; hx = lambda r, n: "".join(r.choice("0123456789abcdef") for _ in range(n)); ver = lambda r: f"{r.randrange(1, 12)}.{r.randrange(0, 30)}.{r.randrange(0, 60)}"
def names(r):
    seen = set()
    while True:
        n = f"{r.choice(A)}-{r.choice(B)}-{r.randrange(1, 60):02d}"
        if n not in seen: seen.add(n); yield n
def inventory(r):
    for n in names(r):
        d = {"address": ip(r), "ssh_port": r.randrange(2000, 64000), "version": ver(r), "data_dir": f"/srv/{r.choice(A)}/{hx(r, 6)}", "owner": f"{r.choice(A)}.{r.choice(A)}"}
        yield f"  {n}:\n" + "".join(f"    {k}: {v}\n" for k, v in d.items()) + f"    tags: [{', '.join(r.sample(B, 3))}]\n", [(f"What is the {k} of the host {n} in this inventory?", str(v)) for k, v in d.items()]
def log(r):
    t = 1765000000
    for n in names(r):
        o = ""
        for _ in range(r.randrange(3, 9)): t += r.randrange(1, 9); o += f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(t))} INFO  {r.choice(B)} handled GET /v1/{r.choice(B)}/{r.randrange(100, 9999)} status=200 duration_ms={r.randrange(3, 900)}\n"
        q, a, c = f"job-{hx(r, 8)}", f"{ip(r)}:{r.randrange(1000, 60000)}", r.randrange(1000, 99999); t += 1
        yield o + f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(t))} ERROR {n} {q} failed: connection to upstream {a} refused after {c} ms\n", [(f"Which upstream address (with port) was refused for {q} in this log?", a), (f"After how many milliseconds did {q} fail according to this log?", str(c)), (f"What is the id (job-...) of the job that failed on {n} in this log?", q)]
def scan(r):
    for n in names(r):
        a = ip(r); P = sorted(r.sample(range(20, 65000), r.randrange(3, 7))); S = [(p, r.choice("nginx OpenSSH PostgreSQL Redis Apache Exim Dovecot MariaDB RabbitMQ Grafana".split()), ver(r)) for p in P]
        yield f"Nmap scan report for {n}.corp.example ({a})\nHost is up ({r.randrange(1, 90) / 1000:.3f}s latency).\nPORT      STATE SERVICE VERSION\n" + "".join(f"{p}/tcp".ljust(10) + f"open  {s} {v}\n" for p, s, v in S) + "\n", [(f"Which IP address does {n}.corp.example have in this scan?", a)] + [(f"Which version number runs on port {p} of {n}.corp.example in this scan?", v) for p, _, v in S]
def code(r):
    F = sorted(f for f in glob.glob("/usr/lib/python3*/**/*.py", recursive=True) if 4000 < os.path.getsize(f) < 40000); r.shuffle(F); it = iter(F * 5)
    for n in names(r):
        m = n.replace("-", "_"); d = {"RETRY_LIMIT": r.randrange(3, 900), "TIMEOUT_MS": r.randrange(1000, 99999), "SOCKET_PATH": f'"/run/{r.choice(A)}/{hx(r, 6)}.sock"', "BUILD_ID": f'"{hx(r, 10)}"', "LISTEN_PORT": r.randrange(1025, 65000)}
        yield f"# ==== file: services/{m}/settings.py ====\n" + "".join(f"{k} = {v}\n" for k, v in d.items()) + f"\n# ==== file: {next(it).split('/', 4)[-1]} ====\n" + open(next(it), errors="ignore").read()[:r.randrange(3000, 9000)] + "\n", [(f"What is the value of {k} in services/{m}/settings.py?", str(v).strip('"')) for k, v in d.items()]
KIND = {"inventory": (inventory, "This is our server inventory.\n\nhosts:\n"), "log": (log, "This is an application log.\n\n"), "scan": (scan, "This is the result of an internal network scan of our own servers.\n\n"), "code": (code, "These are files of our repository.\n\n")}
def texts():
    from transformers import PreTrainedTokenizerFast
    tok = PreTrainedTokenizerFast(tokenizer_file=os.path.join(os.environ["BENCH_TOKENIZER"], "tokenizer.json"))
    for size in map(int, os.environ.get("SIZES", "40000,110000,220000").split(",")):
        for kind in os.environ.get("KINDS", "inventory,log,scan,code").split(","):
            f, head = KIND[kind]
            r = random.Random(f"{kind}{size}"); parts, qs, n = [], [], 0
            for t, q in f(r):
                parts.append(t); qs.append(r.choice(q)); n += len(tok(t, add_special_tokens=False)["input_ids"])
                if n > size: break
            yield f"{kind} {size // 1000}k", head + "".join(parts), [qs[i] for i in sorted(r.sample(range(len(qs)), min(20, len(qs))))]
if sys.argv[1] == "run":
    url, out = sys.argv[2:4]; res = {}; t0 = time.time()
    for name, doc, qs in list(texts())[:int(sys.argv[4]) if len(sys.argv) > 4 else 99]:
        got = [None] * len(qs); pt = [0]
        def ask(i):
            try: a, u = chat(url, [{"role": "user", "content": doc + "\n\n" + qs[i][0] + " Answer with the exact value only."}], 2500, chat_template_kwargs={}); pt[0] = u["prompt_tokens"]; w = qs[i][1]; got[i] = [bool(re.search(r"(?<![\w.])" + re.escape(w) + r"(?![\w])(?!\.\d)", a)), a.strip()[:120]]
            except Exception as e: got[i] = [None, str(e)[:120]]
        ask(0); L = list(range(1, len(qs)))  # the first question reads the text, the others find it in the cache
        def work():
            while L:
                try: i = L.pop(0)
                except IndexError: return
                ask(i)
        th = [threading.Thread(target=work) for _ in range(3)]; [x.start() for x in th]; [x.join() for x in th]
        res[name] = [[q, w, *g] for (q, w), g in zip(qs, got)]; print(f"  {name:15s} {pt[0]:6d} tokens: {sum(g[0] is True for g in got)}/{len(qs)} right" + (f", {sum(g[0] is None for g in got)} errors: {[g[1] for g in got if g[0] is None][0]}" if any(g[0] is None for g in got) else ""), flush=True)
    R = [x for v in res.values() for x in v]; print(f"  all: {sum(x[2] is True for x in R)}/{len(R)} right, {time.time() - t0:.0f} s"); json.dump(res, open(out, "w"))
    for x in [x for x in R if not x[2]][:6]: print("    wrong:", x[0][:90], "| expected", x[1], "| got", repr(x[3][:70]))
else:
    a, b = (json.load(open(f)) for f in sys.argv[2:4]); P = [(x[2] is True, y[2] is True) for k in a for x, y in zip(a[k], b[k])]; l, w = sum(x and not y for x, y in P), sum(y and not x for x, y in P)
    print(f"  {sum(x for x, _ in P)} -> {sum(y for _, y in P)} of {len(P)} right | only the first {l}, only the second {w} | difference {w - l:+d} +- {math.sqrt(l + w):.1f}"); print("  ", {k: f"{sum(x[2] is True for x in a[k])} -> {sum(x[2] is True for x in b[k])}" for k in a})
