"""Attention part of one layer, fp8 against the 4-bit cache (patch 0013), at serving shapes: store, query, read + merge. Microseconds per layer; `sweep` tries kernel settings.
Both see the same scattered selections over a cache of LEN tokens. Order alternates per round, medians are reported."""
import itertools, statistics, sys, time, torch
from vllm.models.qwen4_exp.nvidia.ops import rtx_kv4 as K
from vllm import _custom_ops as ops
from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention
D = "cuda"; BF = torch.bfloat16; RATIO, TOPK = 4, 512; torch.manual_seed(1); sweep = "sweep" in sys.argv
LEN = 131072; one = torch.ones(1, device=D)


def pool(page, width, dtype):
    n = -(-LEN // page); return torch.randint(0, 100, (n + 1, 2, page, width), dtype=dtype, device=D).transpose(1, 2), (1 + torch.randperm(n, device=D)).int()[None, :]


c8, t8 = pool(1152, 512, torch.uint8); c5, t5 = pool(1856, K.SLOT, torch.int16); c5[..., K.SLOT - 2:] = torch.tensor([1.0], dtype=BF).view(torch.int16).item()


def inputs(rows, prefill):
    start = LEN - rows if prefill else LEN - 8; pos = start + torch.arange(rows, device=D) % (rows if prefill else 5)
    vis = int(pos.min() + 1) // 4; ids = torch.stack([torch.randperm(vis, device=D)[:TOPK] for _ in range(min(rows, 64))]).int(); ids = ids[torch.arange(rows, device=D) % len(ids)].contiguous()
    r = lambda h: torch.randn(rows, h, 256, device=D).to(BF)
    return r(16), r(2), r(2), r(16), ids, pos.long(), torch.zeros(rows, dtype=torch.int32, device=D), pos.long()


def fp8(x, prefill, part="all"):
    q, k, v, g, ids, pos, req, sl = x; page = 1152; slots = t8[0][sl // page].long() * page + sl % page
    def f():
        if part != "read": ops.reshape_and_cache_flash(k, v, c8[..., :256], c8[..., 256:], slots, "fp8", one, one)
        q8 = q.to(torch.float8_e4m3fn)
        qsa_sparse_paged_attention(q8, c8[..., :256], c8[..., 256:], ids, t8, req, prefill, torch.empty_like(q), 1.0, 1.0, output_gate=g, positions=pos, compress_ratio=RATIO)
    return f


def kv4(x, prefill, part="all", cfg=None):
    q, k, v, g, ids, pos, req, sl = x; page = 1856; slots = t5[0][sl // page].long() * page + sl % page
    def f():
        if part != "read": K.store(k, v, c5, slots)
        K.attention(K.rotate_query(q), c5, ids, pos, t5, req, prefill, torch.empty_like(q), g, RATIO, cfg)
    return f


def us(f, n):
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n): f()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / n * 1e6


REP = 20  # copies of the op in one CUDA graph: GPU time without Python, as in the live decode step


def graph(f):
    f(); torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, pool=POOL):
        for _ in range(REP): f()
    return lambda: g.replay()


def med(fs, n, rounds=7):
    res = {a: [] for a in fs}
    for f in fs.values(): us(f, 3)
    for r in range(rounds):
        for a in (list(fs) if r % 2 else list(fs)[::-1]): res[a].append(us(fs[a], n))
    return {a: statistics.median(b) for a, b in res.items()}


POOL = torch.cuda.graph_pool_handle()
for rows in (1, 3, 5, 10, 15, 24, 48):
    x = inputs(rows, False); raw = {"fp8": fp8(x, False), "kv4": kv4(x, False), "fp8 read": fp8(x, False, "read"), "kv4 read": kv4(x, False, "read")}
    m = {a: b / REP for a, b in med({a: graph(f) for a, f in raw.items()}, 12).items()}
    print(f"decode  {rows:5d} rows, GPU graph: fp8 {m['fp8']:8.1f} us, kv4 {m['kv4']:8.1f} us ({m['kv4'] / m['fp8'] - 1:+.1%}) | read only {m['fp8 read']:8.1f} / {m['kv4 read']:8.1f} | 10 layers {10 * (m['kv4'] - m['fp8']) / 1e3:+.3f} ms", flush=True)
    if sweep:
        out = []
        for bn, wp, sp, st in itertools.product((16, 32, 64), (1, 2, 4), (4, 8, 16, 32, 64), (1, 2)):
            if sp > -(-2051 // bn): continue
            try: g = graph(kv4(x, False, "read", (bn, wp, sp, st))); us(g, 2); out.append((min(us(g, 6) for _ in range(3)) / REP, bn, wp, sp, st)); del g
            except Exception as e: print("   failed", (bn, wp, sp, st), str(e)[:80])
        print("   best read (us, block, warps, splits, stages):", [(round(a, 1), *b) for a, *b in sorted(out)[:6]], flush=True)
for rows in (512, 2048, 8192):
    x = inputs(rows, True); m = med({"fp8": fp8(x, True), "kv4": kv4(x, True)}, 40 if rows < 4000 else 12, 5)
    print(f"prefill {rows:5d} rows: fp8 {m['fp8']:9.1f} us, kv4 {m['kv4']:9.1f} us ({m['kv4'] / m['fp8'] - 1:+.1%}) | 10 layers {10 * (m['kv4'] - m['fp8']) / 1e3:+.3f} ms", flush=True)
    if sweep:
        out = []
        for bn, wp, sp, st in itertools.product((16, 32, 64, 128), (1, 2, 4), (1, 2), (1, 2, 3)):
            try: f = kv4(x, True, "read", (bn, wp, sp, st)); us(f, 2); out.append((min(us(f, 6) for _ in range(2)), bn, wp, sp, st))
            except Exception as e: print("   failed", (bn, wp, sp, st), str(e)[:80])
        print("   best read (us, block, warps, splits, stages):", [(round(a, 1), *b) for a, *b in sorted(out)[:6]], flush=True)
print("BENCH_OK")
