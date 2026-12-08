"""Endurance: conversations that grow turn by turn, each with its own codes, asked about any earlier turn, next to aborted streams, JSON, long texts and free text. A foreign code in an answer = memory mixed up between requests.
endurance.py <url> <minutes> [workers] [longest context in tokens]"""
import json, random, sys, time, threading, collections; sys.path.insert(0, __file__.rsplit("/", 1)[0]); from rel_common import *
url, mins = sys.argv[1], float(sys.argv[2]); W = int(sys.argv[3]) if len(sys.argv) > 3 else 10; LONG = int(sys.argv[4]) if len(sys.argv) > 4 else 400000
T = corpus(); end = time.time() + 60 * mins; C = collections.Counter(); owner = {}; lock = threading.Lock(); notes = []; lens = []; rs = random.SystemRandom(); WORDS = "amber birch cedar delta ember falcon garnet harbor indigo jasper krypton lagoon meadow nectar onyx prairie quartz raven saffron tundra umbra velvet willow xenon yarrow zephyr".split()
def code(sid):
    with lock:
        while True:
            c = f"{rs.randrange(100000, 999999)}"
            if c not in owner: owner[c] = sid; return c
def session(sid, target, turn_chars):
    rnd = random.Random(sid); msgs, facts, size = [], [], 0
    while size < target and time.time() < end:
        o = rnd.randrange(len(T) - turn_chars); w = [f"{rnd.choice(WORDS)}-{rnd.choice(WORDS)}-{len(facts) + i}" for i in range(2)]; new = [(x, code(sid)) for x in w]; cut = rnd.randrange(turn_chars); txt = T[o:o + turn_chars]; facts += new
        ask, want = rnd.choice(facts); kind = rnd.random(); body = txt[:cut] + "".join(f"\nThe access code of {a} is {b}.\n" for a, b in new) + txt[cut:]
        if kind < .08 and msgs: # a client that gives up in the middle
            chat(url, msgs + [{"role": "user", "content": body + "\n\nRetell the text above in great detail."}], 800, abort_after=rnd.randrange(3, 80)); C["aborted"] += 1
        if kind > .85: # free text in between: long drafts and rollbacks
            a, u = chat(url, msgs + [{"role": "user", "content": body + "\n\nSummarize the text above in about 200 words."}], 400); C["free text"] += 1; C["empty"] += len(a.strip()) < 40
        kw = {"response_format": {"type": "json_schema", "json_schema": {"name": "a", "strict": True, "schema": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"], "additionalProperties": False}}}} if rnd.random() < .2 else {}
        m = msgs + [{"role": "user", "content": body + f"\n\nWhat is the access code of {ask}? Answer with the code only" + (" as JSON." if kw else ".")}]; a, u = chat(url, m, 40, **kw); size = u["prompt_tokens"]; lens.append(size); C["asked"] += 1
        if want in a: C["right"] += 1
        else:
            C["wrong"] += 1; other = [c for c in owner if c in a and owner[c] != sid]; C["FOREIGN CODE"] += bool(other); notes.append(f"session {sid}, {size} tokens, {ask}: expected {want}, got {a[:80]!r}" + (" <- FOREIGN" if other else ""))
        msgs = m + [{"role": "assistant", "content": a}]
def worker(k):
    i = 0
    while time.time() < end:
        i += 1
        try: session(k * 1000 + i, LONG if k == 0 else rs.choice([4000, 10000, 10000, 30000, 80000]), 160000 if k == 0 else rs.choice([3000, 9000, 24000])); C["sessions"] += 1
        except Exception as e: C["errors"] += 1; notes.append(f"error {k}: {str(e)[:160]}"); time.sleep(2)
p0, t0 = metric(url, "vllm:num_preemptions_total"), time.time(); th = [threading.Thread(target=worker, args=(k,), daemon=True) for k in range(W)]; [x.start() for x in th]; [x.join(max(1, end + 400 - time.time())) for x in th]
print(f"  endurance {(time.time() - t0) / 60:.0f} min, {W} workers: {dict(C)} | longest {max(lens or [0])} tokens, {sum(x > 262144 for x in lens)} questions above 262k | preempted {metric(url, 'vllm:num_preemptions_total') - p0:.0f} | stuck {sum(x.is_alive() for x in th)}"); [print("   ", x) for x in notes[:12]]
