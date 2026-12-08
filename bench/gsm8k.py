"""400 GSM8K problems with low thinking, 8 at a time: final number right? gsm8k.py <url> <parquet> <out.json> [n]"""
import json, re, sys, time, threading, queue; sys.path.insert(0, __file__.rsplit("/", 1)[0]); from rel_common import *
url, pq, out = sys.argv[1:4]; n = int(sys.argv[4]) if len(sys.argv) > 4 else 400
if pq.endswith(".json"): rows = json.load(open(pq))
else: import pyarrow.parquet as P; rows = P.read_table(pq).to_pylist()
rows = rows[:n]; q = queue.Queue(); [q.put(i) for i in range(len(rows))]; res = {}; t = time.time(); num = lambda s: (re.findall(r"-?\d[\d,]*\.?\d*", s) or ["x"])[-1].replace(",", "").rstrip(".").removesuffix(".00")
def work():
    while True:
        try: i = q.get_nowait()
        except queue.Empty: return
        try: a, u = chat(url, [{"role": "user", "content": rows[i]["question"] + "\n\nEnd with a last line 'Answer: <number>'."}], 3000, chat_template_kwargs={"reasoning_effort": "low"}); res[i] = [num(a.split("Answer:")[-1]) == num(rows[i]["answer"].split("####")[-1]), u["completion_tokens"]]
        except Exception as e: res[i] = [None, str(e)[:100]]
th = [threading.Thread(target=work) for _ in range(8)]; [x.start() for x in th]; [x.join() for x in th]
bad = [v for v in res.values() if v[0] is None]; print(f"  GSM8K: {sum(v[0] is True for v in res.values())}/{len(res)} right, {len(bad)} errors, {sum(v[1] for v in res.values() if v[0] is not None) / max(1, len(res) - len(bad)):.0f} tokens per answer, {time.time() - t:.0f} s", bad[:2]); json.dump(res, open(out, "w"))
