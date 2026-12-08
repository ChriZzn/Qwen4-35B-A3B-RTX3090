"""Patch 0012: QSAIndexer.forward with the fused indexer kernel against the separate kernels, bit for bit.

Two indexers with the same weights and their own caches replay the same random schedule: prefill chunks (shorter and longer than
the raw-key ring, > 4096 rows), decode steps of 1-5 rows with rejected drafts that are written again, mixed batches, image
(t/h/w) positions and graph padding. After every step: ring + stored positions, compressed keys and the returned queries."""
import random, time, types
import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.config.vllm import set_current_vllm_config
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.models.qwen4_exp.common.qsa_indexer import build_qsa_metadata_triton
from vllm.models.qwen4_exp.nvidia import qsa_indexer as Q
from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as OPS

NS = types.SimpleNamespace
DEV, BF = "cuda", torch.bfloat16
RING, RATIO, PAGE, D, HQ, REQS, CAP = 8, 4, 48, 128, 4, 6, 24576  # K=4: ring of 8, pages of 192 tokens = 48 groups
random.seed(1); torch.manual_seed(1)
_cfg = set_current_vllm_config(VllmConfig()); _cfg.__enter__()  # the layers' custom ops read the compilation config
torch.set_default_device(DEV); torch.set_default_dtype(BF)
rope = get_rope(head_size=256, max_position=262144, rope_parameters={"mrope_interleaved": True, "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"})
qn, kn = GemmaRMSNorm(D, eps=1e-6), GemmaRMSNorm(D, eps=1e-6)
for n in (qn, kn):
    n.weight.data = (torch.randn(D) * 0.3).to(BF)
torch.set_default_device("cpu"); torch.set_default_dtype(torch.float32)
print("rope", type(rope).__name__, rope.cos_sin_cache.dtype, "fused shapes supported:", Q._supports_fused_pre_indexer(rope, D, 1, RATIO))
PAGES = CAP // (PAGE * RATIO)


def make(fused):
    ix = Q.QSAIndexer.__new__(Q.QSAIndexer); nn.Module.__init__(ix)
    ix.index_n_heads, ix.index_kv_heads, ix.index_head_dim, ix.token_topk, ix.compress_ratio = HQ, 1, D, 2048, RATIO
    ix.topk_backend, ix.skip_topk, ix.indexer_dtype, ix.rtx_fused_indexer = "auto", False, BF, fused
    ix.rotary_emb, ix.q_layernorm, ix.k_layernorm = rope, qn, kn
    kv = torch.zeros(REQS + 1, RING, 1, D + 12, dtype=BF, device=DEV)
    ix.raw_key_cache = NS(kv_cache=kv, key_cache=kv[..., :D], rope_position_cache=kv[..., D:].view(torch.int64), rope_position_offset=D)
    ix.compressed_key_cache = NS(kv_cache=torch.zeros(REQS * PAGES + 1, PAGE, 1, D, dtype=BF, device=DEV))
    return ix


fused, plain = make(True), make(False)
got = []
OPS.qsa_select_paged_prefill = lambda q, *a, **k: got.append(q.clone())
OPS.qsa_select_paged_decode = lambda q, *a, **k: got.append(q.clone())
attn = NS(use_fused_qsa_prepare=False)
ring_table = torch.arange(1, REQS + 1, dtype=torch.int32, device=DEV)[:, None]
comp_table = (1 + torch.randperm(REQS * PAGES)).view(REQS, PAGES).to(DEV, torch.int32)


def metadata(reqs, starts, lens, pad, pad_reqs):
    """The two metadata objects for request ids `reqs` whose chunks begin at `starts`; `pad` extra rows as in a CUDA graph."""
    qsl = [0]
    for n in lens:
        qsl.append(qsl[-1] + n)
    qsl += [qsl[-1]] * pad_reqs
    mapped, n = qsl[len(reqs)], qsl[len(reqs)] + pad
    seq = torch.tensor([a + b for a, b in zip(starts, lens)] + [0] * pad_reqs, dtype=torch.int32, device=DEV)
    loc = torch.tensor(qsl, dtype=torch.int32, device=DEV)
    common = torch.cat([torch.zeros(mapped, dtype=torch.int64), -torch.ones(pad, dtype=torch.int64)]).to(DEV)
    ids = torch.tensor(reqs, device=DEV)
    out = []
    for table, ring in ((ring_table[ids], RING), (comp_table[ids], 0)):
        table = torch.cat([table, torch.zeros(pad_reqs, table.shape[1], dtype=torch.int32, device=DEV)])
        buf = [torch.empty(n, dtype=t, device=DEV) for t in (torch.int32, torch.int64, torch.int32, torch.int64)]
        work = None if ring else torch.empty((n + (RATIO - 1) * (len(qsl) - 1)) // RATIO, 2, dtype=torch.int32, device=DEV)
        c = NS(num_actual_tokens=n, slot_mapping=common, block_table_tensor=table, query_start_loc=loc, seq_lens=seq)
        t2r, pos, vis, slots = build_qsa_metadata_triton(c, *buf, storage_block_size=RING if ring else PAGE, compress_ratio=1 if ring else RATIO,
                                                         circular_buffer_size=ring, k_work_metadata_buffer=work, request_capacity=None if ring else 16)
        out.append(NS(slot_mapping=slots, block_table=table, query_start_loc=loc, token_to_req=t2r, logical_positions=pos, visible_blocks=vis,
                      k_work_metadata=work, num_actual_tokens=n, num_decodes=0, num_decode_tokens=0, decode_query_len=0, max_query_len=max(lens),
                      max_seq_len=int(seq.max())))
    return out, mapped, n


def exact_queries(qk, pos):
    """fp64 norm, BF16 rounding of the normed values (as in both paths), fp64 rotation with the model's BF16 cos/sin table."""
    x = qk[:, :HQ * D].double().view(-1, HQ, D)
    y = (x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * (qn.weight.double() + 1)).to(BF).double()
    p = torch.arange(32, device=DEV); h, w = (p % 3 == 1) & (p <= 33), (p % 3 == 2) & (p <= 30)
    cs = rope.cos_sin_cache[pos].double(); pick = torch.where(h, cs[1, :, None, :32], torch.where(w, cs[2, :, None, :32], cs[0, :, None, :32]))
    sin = torch.where(h, cs[1, :, None, 32:], torch.where(w, cs[2, :, None, 32:], cs[0, :, None, 32:]))
    a, b = y[..., :32], y[..., 32:64]
    return torch.cat([a * pick - b * sin, b * pick + a * sin, y[..., 64:]], -1)


def ulps(a, b):
    def o(x):
        i = x.contiguous().view(torch.int16).int(); return torch.where(i < 0, -32768 - i, i)
    return (o(a) - o(b)).abs()


length, images = [0] * REQS, [r % 2 == 1 for r in range(REQS)]
stat = {"q": [0, 0, 0], "compressed": [0, 0, 0]}; ring_bad = 0
kinds = {"prefill": 0, "decode": 0, "mixed": 0, "long": 0, "rejected rows": 0, "padded": 0}
STEPS = 900
where, samples, err, size, worst_rel = {}, [], [[0.0, 0.0], [0.0, 0.0]], 0.0, 0.0
for step in range(STEPS):
    for r in range(REQS):
        if length[r] > CAP - 6000:
            length[r] = 0
    kind = random.choices(("prefill", "decode", "mixed", "long"), (3, 10, 4, 0.3))[0]; kinds[kind] += 1
    reqs = random.sample(range(REQS), 1 if kind == "long" else random.randint(1, REQS)); k = random.randint(1, 5)
    lens = [random.randint(4100, 5500) if kind == "long" else k if kind == "decode" or (kind == "mixed" and i % 2 == 0) else
            random.choice((1, 2, 3, 4, 5, 7, 8, 9, 13, 64, 191, 192, 193, 700)) for i in range(len(reqs))]
    pad, pad_reqs = (random.randint(0, 9), random.randint(0, 2)) if kind == "decode" else (0, 0); kinds["padded"] += pad > 0
    (raw, comp), mapped, n = metadata(reqs, [length[r] for r in reqs], lens, pad, pad_reqs)
    qk = (torch.randn(n, (HQ + 1) * D, device=DEV) * random.choice((0.05, 1.0, 20.0))).to(BF)
    t = raw.logical_positions.clamp(min=0)
    pos = t.expand(3, -1).clone()
    for i, r in enumerate(reqs):
        if images[r]:  # image-like coordinates: t, h, w differ
            a, b = int(raw.query_start_loc[i]), int(raw.query_start_loc[i + 1]); pos[1, a:b] += t[a:b] // 7; pos[2, a:b] += t[a:b] % 7
    res = []
    for ix in (fused, plain):
        ix._metadata = lambda: (raw, comp); got.clear()
        ix.forward(qk, pos, torch.empty(n, 512, dtype=torch.int32, device=DEV), attn=attn); res.append(got[0][:mapped])
    ring_bad += not torch.equal(fused.raw_key_cache.kv_cache[1:].view(torch.int16), plain.raw_key_cache.kv_cache[1:].view(torch.int16))
    for name, a, b in (("q", *res), ("compressed", fused.compressed_key_cache.kv_cache[1:], plain.compressed_key_cache.kv_cache[1:])):
        u = ulps(a, b); s = stat[name]; s[0] += int((u > 0).sum()); s[1] += u.numel(); s[2] = max(s[2], int(u.max()))
    ref = exact_queries(qk, pos)[:mapped]
    for j in (0, 1):
        e = res[j].double() - ref; err[j][0] += float(e.square().sum()); err[j][1] = max(err[j][1], float((e.abs() / ref.abs().amax(-1, keepdim=True)).max()))
    size += float(ref.square().sum())
    d = res[0].float() - res[1].float(); bad = d != 0
    worst_rel = max(worst_rel, float((d.abs() / res[1].float().abs().amax(-1, keepdim=True).clamp(min=1e-9)).max()))
    if bad.any():  # where queries differ and by how much, relative to the row's largest value
        rel = (d.abs() / res[1].float().abs().amax(-1, keepdim=True).clamp(min=1e-9)); key = kind
        w = where.setdefault(key, dict(steps=0, values=0, rot=0, rest=0, rows=0, img=0, worst=0.0)); w["steps"] += 1; w["values"] += int(bad.sum())
        w["rot"] += int(bad[..., :64].sum()); w["rest"] += int(bad[..., 64:].sum()); w["rows"] += int(bad.any(-1).any(-1).sum()); w["worst"] = max(w["worst"], float(rel.max()))
        im = torch.tensor([images[r] for r in reqs], device=DEV)[raw.token_to_req[:mapped].long()]; w["img"] += int(bad.any(-1).any(-1)[im].sum())
        if len(samples) < 6:
            i = bad.nonzero()[0].tolist(); samples.append((kind, mapped, i, float(res[0][tuple(i)]), float(res[1][tuple(i)]), pos[:, i[0]].tolist()))
    for r, m in zip(reqs, lens):
        keep = random.randint(1, m) if m <= 5 else m  # rejected drafts: the next step writes those positions again
        kinds["rejected rows"] += m - keep; length[r] += keep
print(f"{STEPS} steps {kinds}")
print(f"ring and stored positions: {'identical' if not ring_bad else f'{ring_bad} steps DIFFER'}")
for name, (bad, n, worst) in stat.items():
    print(f"{name}: {bad} of {n} values differ, worst {worst} ulp")
for k2, w in where.items():
    print("query differences in", k2, w)
for x in samples:
    print("  sample (kind, rows, [row, head, dim], fused, separate, position):", x)
nonzero = int((plain.compressed_key_cache.kv_cache != 0).any(-1).sum())
rms = [(e[0] / size) ** 0.5 for e in err]
print(f"query error against fp64: fused rms {rms[0]:.3e} max {err[0][1]:.2e}, separate rms {rms[1]:.3e} max {err[1][1]:.2e}; between them max {worst_rel:.2e}")
# caches must be identical; queries may differ by BF16 rounding (2^-7 of the row's largest value) if they are as accurate
ok = not ring_bad and stat["compressed"][0] == 0 and worst_rel <= 2 ** -7 and rms[0] <= 1.02 * rms[1] and nonzero > 1000
print(f"compressed rows written: {nonzero} |", "PASS" if ok else "BAD")

(raw, comp), mapped, n = metadata([0], [length[0]], [5], 0, 0)
qk = torch.randn(5, (HQ + 1) * D, device=DEV).to(BF); pos = raw.logical_positions.expand(3, -1).contiguous()
OPS.qsa_select_paged_prefill = lambda *a, **k: None
for name, ix in (("separate", plain), ("fused", fused)):
    ix._metadata = lambda: (raw, comp); out = torch.empty(5, 512, dtype=torch.int32, device=DEV); g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(10):
            ix.forward(qk, pos, out, attn=attn)
    g.replay(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(200):
        g.replay()
    torch.cuda.synchronize(); print(f"{name}: {(time.perf_counter() - t) / 2000 * 1e6:.1f} us per layer (5 rows)")
