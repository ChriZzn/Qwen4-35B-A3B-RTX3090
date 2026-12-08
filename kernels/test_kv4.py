"""Patch 0013: the 4-bit KV cache kernels against exact arithmetic on Q/K/V of the real model, next to the fp8 kernels on the same inputs.

    python quality/kv_sim.py --model BF16 --data long.jsonl --formats bf16 --layers 8 --limit 1 --dump qkv.pt --out /dev/null
    docker run --rm --gpus all -v .:/r:ro -e PYTHONPATH=/r/quality --entrypoint python3 qwen4-rtx3090 /r/kernels/test_kv4.py /r/qkv.pt"""
import random, sys, torch
import kv_formats as F
from vllm.models.qwen4_exp.nvidia.ops import rtx_kv4 as K
from vllm import _custom_ops as ops
from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention
D = "cuda"; BF = torch.bfloat16; random.seed(5); torch.manual_seed(5); PAGE, RATIO, TOPK = 1856, 4, 512
calls = torch.load(sys.argv[1]); R = F.rotation(256, D).double(); bad = 0


def check(name, ok, info=""):
    global bad
    bad += not ok; print(("ok   " if ok else "FAIL ") + name, info, flush=True)


for li, (q, k, v) in enumerate(calls):
    q, k, v = (x.to(D, BF).contiguous() for x in (q, k, v)); L = q.shape[0]; pages = -(-L // PAGE); nb = 2 * pages + 3  # [T, heads, 256]
    print(f"== attention layer {li}: {L} tokens, |Q| rms {q.float().square().mean().sqrt():.3f} max {q.abs().max():.1f}, K {k.float().square().mean().sqrt():.3f} / {k.abs().max():.1f}, V {v.float().square().mean().sqrt():.4f} / {v.abs().max():.2f}")
    table = torch.tensor(random.sample(range(1, nb), 2 * pages), dtype=torch.int32, device=D).view(2, pages); pos = torch.arange(L, device=D)
    slots = table[1][pos // PAGE].long() * PAGE + pos % PAGE; cut = slots.clone(); cut[::97] = -1
    # engine layout: [blocks, heads, page, content], seen as [blocks, page, heads, content]
    c5 = torch.full((nb, 2, PAGE, K.SLOT), 0x5A5A, dtype=torch.int16, device=D).transpose(1, 2); before = c5.clone(); K.store(k, v, c5, cut)
    flat = c5.reshape(-1, 2, K.SLOT); touched = torch.zeros(nb * PAGE, dtype=torch.bool, device=D); touched[cut[cut >= 0]] = True
    check("store writes only its slots, skips -1", bool((flat[~touched] == before.reshape(-1, 2, K.SLOT)[~touched]).all()))
    K.store(k, v, c5, slots); got = K.decode_torch(c5.reshape(-1, 2, K.SLOT)[slots])
    for n, x, g in zip("KV", (k, v), got):
        y = x.float() @ R.float().T; want = F.lut4(y, True).double(); d = (g - want).abs(); step = (want.abs().amax(-1, keepdim=True) / 15).clamp(min=1e-12)
        far = d > 0.3 * step; moved = far.double().mean(-1) > 0.2; s_off = far[~moved].double().mean().item(); s_mv = moved.double().mean().item(); e1, e0 = ((g - y.double()).norm() / y.double().norm()).item(), ((want - y.double()).norm() / y.double().norm()).item()
        check(f"store {n} equals the tested format", s_off < 2e-3 and s_mv < 2e-3 and abs(e1 / e0 - 1) < 2e-3, f"other code {s_off:.1e}, vectors with another scale {s_mv:.1e}, rounding error {e1:.5f} (format {e0:.5f})")
    z = torch.zeros(3, 2, 256, dtype=BF, device=D); cz = torch.full((1, PAGE, 2, K.SLOT), 7, dtype=torch.int16, device=D); K.store(z, z, cz, torch.arange(3, device=D)); g = K.decode_torch(cz[0, :3]); check("zero vectors stay zero", all(bool((x == 0).all()) for x in g))
    K5, V5 = (g @ R for g in got)  # what attention must see
    fk = torch.zeros((nb, 2, PAGE, 512), dtype=torch.uint8, device=D).transpose(1, 2); one = torch.ones(1, device=D)
    ops.reshape_and_cache_flash(k, v, fk[..., :256], fk[..., 256:], slots, "fp8", one, one); f8 = lambda x: x.float().clamp(-448, 448).to(torch.float8_e4m3fn)
    K8, V8 = f8(k).double(), f8(v).double()

    def case(rows_pos, prefill, name, cfg=None):
        n = len(rows_pos); p = torch.tensor(rows_pos, device=D); ids = torch.full((n, TOPK), -1, dtype=torch.int32, device=D)
        for i, x in enumerate(rows_pos):
            vis = (x + 1) // RATIO; m = min(vis, TOPK)
            if m: ids[i, :m] = torch.randperm(vis, device=D)[:m].int()
        req = torch.ones(n, dtype=torch.int32, device=D); gate = torch.randn(n, 16, 256, device=D).to(BF); qq = q[p.clamp(min=0)]; e5 = e8 = r5 = 0.0
        o5 = K.attention(K.rotate_query(qq), c5, ids, p, table, req, prefill, torch.empty_like(qq), gate, RATIO, cfg).double()
        q8 = f8(qq); o8 = qsa_sparse_paged_attention(q8, fk[..., :256], fk[..., 256:], ids, table, req, prefill, torch.empty_like(qq), 1.0, 1.0, output_gate=gate, positions=p, compress_ratio=RATIO).double()
        for i in random.sample(range(n), min(n, 24)):
            x = rows_pos[i]; t = [] if x < 0 else [4 * b + j for b in ids[i].tolist() if b >= 0 for j in range(4)] + list(range((x + 1) // 4 * 4, x + 1))
            def exact(Q, KK, VV):
                if not t: return torch.zeros(16, 256, dtype=torch.double, device=D)
                o = torch.cat([torch.softmax(Q[8 * h:8 * h + 8] @ KK[t, h].T / 16, -1) @ VV[t, h] for h in (0, 1)]); return o * torch.sigmoid(gate[i].double())
            a, b = exact(qq[i].double(), K5, V5), exact(q8[i].double(), K8, V8); s = a.norm().clamp(min=1e-9)
            e5 = max(e5, ((o5[i] - a).norm() / s).item()); e8 = max(e8, ((o8[i] - b).norm() / b.norm().clamp(min=1e-9)).item())
        check(name, e5 < max(0.006, 1.5 * e8) and bool(torch.isfinite(o5).all()), f"worst row: 4-bit kernel {e5:.2e}, fp8 kernel {e8:.2e}")
    top = L - 1
    case([top], False, "1 row"); case([top - 4 + i for i in range(5)], False, "5 rows (draft check)"); case([0, 1, 2, 3, 4, 5, 6, 7, 30, 31, 32, 2047, 2048, 2051], False, "short contexts and open groups")
    case([random.randrange(L) for _ in range(40)], False, "40 rows"); case([random.randrange(L) for _ in range(200)], False, "200 rows"); case(list(range(2048)), True, "prefill 2,048 rows"); case([-1, top, -1], False, "padding rows")
    for cfg in ((32, 1, 1, 2), (64, 2, 4, 2), (32, 1, 64, 2), (32, 2, 16, 1), (16, 1, 8, 2)): case([top - 2, top - 1, top], False, f"block {cfg[0]}, {cfg[1]} warps, {cfg[2]} splits, {cfg[3]} stages", cfg)
print("ALL PASSED" if not bad else f"{bad} FAILED")
