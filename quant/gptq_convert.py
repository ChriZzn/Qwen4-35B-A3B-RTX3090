#!/usr/bin/env python3
"""Qwen4-35B-A3B BF16 -> compressed-tensors checkpoint for vLLM on one 24 GB GPU.

  routed experts (40 layers)   INT4 symmetric, group G (default 128), GPTQ with per-expert Hessians from the tokens
                               the router actually sends to each expert (calibration pass, layer streaming); experts
                               that saw too few tokens fall back to RTN with an MSE clip search
  MTP experts                  INT4 RTN + MSE clip search (no calibration path through the MTP block)
  dense projections            INT8 per output channel, symmetric (RTN): linear-attn qkv/z/out, attention q/k/v/o,
                               shared expert gate/up/down  (--dense int8|bf16)
  everything else              BF16 copy (embeddings, lm_head, routers, norms, conv, a/b projections, indexer,
                               hyper-connections, PLE projections, vision, MTP non-expert parts)
  n-gram table                 not written (--ngram skip) or written as-is (--ngram copy); vLLM reads it from the
                               source checkpoint with --engram-config.disk_offload or from a converted table

Peak memory: one decoder layer's BF16 weights + 256 expert Hessians (2048^2 fp32 each = 4 GiB) on the GPU.

    python gptq_convert.py --model models/Qwen4-35B-A3B --calib calib.jsonl --out models/q4-w4g128
"""
import argparse, json, math, os, re, shutil, sys, time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "quality"))
from ref_logits import TensorStore, NgramRows, NgramNvfp4Rows, materialize  # noqa: E402

DENSE_RE = re.compile(r"\.(linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|self_attn\.(q_proj|k_proj|v_proj|o_proj)"
                      r"|mlp\.shared_expert\.(gate_proj|up_proj|down_proj))\.weight$")


# ---------------------------------------------------------------- quantizers
def rtn_scales(w, bits, group, grid=(1.0, 0.95, 0.9, 0.85, 0.8, 0.75)):
    """w [..., N, K] -> scales [..., N, K/group] (bf16-rounded, MSE-best over clip ratios)."""
    *lead, n, k = w.shape
    wg = w.float().reshape(*lead, n, k // group, group)
    qmax, qmin = 2 ** (bits - 1) - 1, -(2 ** (bits - 1))
    base = torch.maximum(wg.amax(-1, keepdim=True).clamp(min=0) / qmax,
                         (-wg.amin(-1, keepdim=True)).clamp(min=0) / -qmin).clamp(min=1e-10)
    best_e = best_s = None
    for p in grid:
        s = (base * p).to(torch.bfloat16).float()
        e = ((torch.clamp(torch.round(wg / s), qmin, qmax) * s - wg) ** 2).sum(-1, keepdim=True)
        if best_e is None:
            best_e, best_s = e, s
        else:
            m = e < best_e
            best_e, best_s = torch.where(m, e, best_e), torch.where(m, s, best_s)
    return best_s.squeeze(-1)


def rtn_params_asym(w, bits, group, grid=(1.0, 0.95, 0.9, 0.85, 0.8, 0.75)):
    """w [..., N, K] -> (scales, zeros) [..., N, K/group]: unsigned grid 0..2^bits-1 over a shrunk [min, max]
    (bf16-rounded scales, integer zeros), MSE-best per group."""
    *lead, n, k = w.shape
    wg = w.float().reshape(*lead, n, k // group, group)
    qmax = 2 ** bits - 1
    lo = wg.amin(-1, keepdim=True).clamp(max=0)
    hi = wg.amax(-1, keepdim=True).clamp(min=0)
    best_e = best_s = best_z = None
    for p in grid:
        s = ((hi - lo) * p / qmax).clamp(min=1e-10).to(torch.bfloat16).float()
        z = torch.clamp(torch.round(-lo * p / s), 0, qmax)
        q = torch.clamp(torch.round(wg / s) + z, 0, qmax)
        e = (((q - z) * s - wg) ** 2).sum(-1, keepdim=True)
        if best_e is None:
            best_e, best_s, best_z = e, s, z
        else:
            m = e < best_e
            best_e, best_s, best_z = torch.where(m, e, best_e), torch.where(m, s, best_s), torch.where(m, z, best_z)
    return best_s.squeeze(-1), best_z.squeeze(-1)


def hadamard(n, device):
    """Orthonormal Sylvester Hadamard matrix (n a power of two), fp32."""
    h = torch.ones(1, 1, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / h.shape[0] ** 0.5


def rot_matrix(k, block, device):
    """Block-diagonal Hadamard rotation of size k (blocks of `block`; block >= k gives the full Hadamard)."""
    b = min(block, k)
    return torch.block_diag(*[hadamard(b, device)] * (k // b))


# MoE-block inputs that see the rotated activation (router, shared-expert gate and gate/up projections)
ROT_INPUT_RE = re.compile(r"\.mlp\.(gate|shared_expert_gate|shared_expert\.(gate_proj|up_proj))\.weight$")


def rtn_params(w, bits, group, asym=False):
    """(scales, zeros or None)"""
    return rtn_params_asym(w, bits, group) if asym else (rtn_scales(w, bits, group), None)


def quant_with_params(w, s, z, bits, group):
    """signed int8 codes; asymmetric codes are stored as (unsigned code - 2^(bits-1)) so that pack_int's offset
    restores the unsigned value (compressed-tensors convention)."""
    if z is None:
        return quant_with_scales(w, s, bits, group)
    *lead, n, k = w.shape
    qmax, off = 2 ** bits - 1, 2 ** (bits - 1)
    q = torch.clamp(torch.round(w.float().reshape(*lead, n, k // group, group) / s.unsqueeze(-1)) + z.unsqueeze(-1),
                    0, qmax)
    return (q - off).reshape(*lead, n, k).to(torch.int8)


def dequant(q, s, z, group, bits=4):
    qg = q.float().reshape(*q.shape[:-1], -1, group)
    if z is not None:
        qg = qg + 2 ** (bits - 1) - z.unsqueeze(-1)
    return (qg * s.unsqueeze(-1)).reshape(q.shape)


def quant_with_scales(w, s, bits, group):
    *lead, n, k = w.shape
    qmax, qmin = 2 ** (bits - 1) - 1, -(2 ** (bits - 1))
    q = torch.clamp(torch.round(w.float().reshape(*lead, n, k // group, group) / s.unsqueeze(-1)), qmin, qmax)
    return q.reshape(*lead, n, k).to(torch.int8)


def gptq_batched(W, H, bits, group, damp=0.01, blocksize=128, act_order=False, asym=False):
    """GPTQ over a batch of matrices. W [E, N, K] (fp32, modified copy), H [E, K, K] -> (q int8 [E,N,K], s [E,N,K/G]).

    Default: scales of each group are chosen (MSE clip search) from the error-compensated weights when the group
    starts. act_order: columns in descending H-diagonal order per matrix with static group scales (MSE clip search on
    the original weights), so the stored layout stays plain grouped int4 (no g_idx). asym: unsigned codes with a
    zero point per group. Returns (q int8 [E,N,K], s [E,N,K/G], z [E,N,K/G] or None); see quant_with_params."""
    E, N, K = W.shape
    W = W.clone().float()
    H = H.clone().float()
    diag = torch.diagonal(H, dim1=1, dim2=2)
    dead = diag == 0
    diag[dead] = 1.0
    W.masked_fill_(dead.unsqueeze(1), 0.0)
    d = damp * diag.mean(dim=1, keepdim=True)
    perm = Scol = S_static = Zcol = Z_static = None
    if act_order:
        S_static, Z_static = rtn_params(W, bits, group, asym)
        perm = torch.argsort(torch.diagonal(H, dim1=1, dim2=2), dim=1, descending=True)
        pn = perm.unsqueeze(1).expand(E, N, K)
        W = torch.gather(W, 2, pn)
        H = torch.gather(H, 1, perm.unsqueeze(2).expand(E, K, K))
        H = torch.gather(H, 2, perm.unsqueeze(1).expand(E, K, K))
        Scol = torch.gather(S_static.repeat_interleave(group, dim=2), 2, pn)
        if asym:
            Zcol = torch.gather(Z_static.repeat_interleave(group, dim=2), 2, pn)
    H += torch.diag_embed(d.expand(-1, K))
    L = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(L)
    Hinv = torch.linalg.cholesky(Hinv, upper=True)  # [E, K, K]
    Q = torch.zeros(E, N, K, dtype=torch.int8, device=W.device)
    S = torch.zeros(E, N, K // group, dtype=torch.float32, device=W.device)
    Z = torch.zeros_like(S) if asym else None
    qmax, qmin = 2 ** (bits - 1) - 1, -(2 ** (bits - 1))
    uqmax, off = 2 ** bits - 1, 2 ** (bits - 1)
    for b0 in range(0, K, blocksize):
        b1 = min(b0 + blocksize, K)
        W1 = W[:, :, b0:b1].clone()
        Err = torch.zeros_like(W1)
        Hb = Hinv[:, b0:b1, b0:b1]
        for i in range(b1 - b0):
            col = b0 + i
            if act_order:
                s = Scol[:, :, col]
                z = Zcol[:, :, col] if asym else None
            elif col % group == 0:
                g = col // group
                # scales from the current (updated) weights of this group
                blk = torch.cat([W1[:, :, i:], W[:, :, b1:]], dim=2)[:, :, :group]
                sg, zg = rtn_params(blk, bits, group, asym)
                S[:, :, g] = sg[:, :, 0]
                if asym:
                    Z[:, :, g] = zg[:, :, 0]
            if not act_order:
                s = S[:, :, col // group]
                z = Z[:, :, col // group] if asym else None
            w = W1[:, :, i]
            if asym:
                qu = torch.clamp(torch.round(w / s) + z, 0, uqmax)
                Q[:, :, col] = (qu - off).to(torch.int8)
                dq = (qu - z) * s
            else:
                q = torch.clamp(torch.round(w / s), qmin, qmax)
                Q[:, :, col] = q.to(torch.int8)
                dq = q * s
            err = (w - dq) / Hb[:, i, i].unsqueeze(1)
            W1[:, :, i:] -= err.unsqueeze(2) * Hb[:, i, i:].unsqueeze(1)
            Err[:, :, i] = err
        W[:, :, b1:] -= torch.bmm(Err, Hinv[:, b0:b1, b1:])
    if act_order:
        inv = torch.argsort(perm, dim=1).unsqueeze(1).expand(E, N, K)
        Q = torch.gather(Q, 2, inv)
        S, Z = S_static, Z_static
    return Q, S, Z


def pack_int(q, bits=4):
    """int8 [..., N, K] signed -> int32 [..., N, K*bits/32] (compressed-tensors pack_to_int32: value + 2^(bits-1),
    little-endian within each int32)."""
    *lead, n, k = q.shape
    per = 32 // bits
    u = (q.to(torch.int64) + (1 << (bits - 1))).reshape(*lead, n, k // per, per)
    shifts = torch.arange(per, device=q.device, dtype=torch.int64) * bits
    packed = (u << shifts).sum(-1)
    return torch.where(packed >= (1 << 31), packed - (1 << 32), packed).to(torch.int32)


def pack_int4(q):
    return pack_int(q, 4)


def int8_channel(w):
    """w [N, K] -> (q int8 [N, K], scale bf16 [N, 1]) symmetric per output channel."""
    s = (w.float().abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-10).to(torch.bfloat16)
    q = torch.clamp(torch.round(w.float() / s.float()), -127, 127).to(torch.int8)
    return q, s


# ---------------------------------------------------------------- writer
class ShardWriter:
    def __init__(self, out, max_bytes=4 << 30):
        self.out, self.max, self.buf, self.size, self.n, self.map = out, max_bytes, {}, 0, 0, {}

    def add(self, name, t):
        t = t.contiguous().cpu()
        self.buf[name] = t
        self.size += t.numel() * t.element_size()
        if self.size >= self.max:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        self.n += 1
        fn = f"model-{self.n:05d}.safetensors"
        save_file(self.buf, os.path.join(self.out, fn), metadata={"format": "pt"})
        for k in self.buf:
            self.map[k] = fn
        self.buf, self.size = {}, 0

    def finish(self):
        self.flush()
        total = sum(os.path.getsize(os.path.join(self.out, f)) for f in set(self.map.values()))
        json.dump({"metadata": {"total_size": total}, "weight_map": self.map},
                  open(os.path.join(self.out, "model.safetensors.index.json"), "w"), indent=1)


def add_expert_tensors(wr, prefix, e, proj, q, s, shape, z=None):
    base = f"{prefix}.{e}.{proj}"
    wr.add(base + ".weight_packed", pack_int4(q))
    wr.add(base + ".weight_scale", s.to(torch.bfloat16))
    if z is not None:  # [N, K/G] unsigned -> int32 [N/8, K/G], 8 output channels per int32 (packed_dim 0)
        wr.add(base + ".weight_zero_point", pack_int((z - 8).to(torch.int8).t().contiguous(), 4).t().contiguous())
    wr.add(base + ".weight_shape", torch.tensor(list(shape), dtype=torch.int64))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--calib", required=True, help="jsonl with {ids: [...]} (calibration, not the eval set)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--dense", default="int8", choices=["int8", "bf16"])
    ap.add_argument("--min-tokens", type=int, default=64, help="experts with fewer calibration tokens get RTN")
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--rtn-only", action="store_true", help="no calibration pass: RTN+MSE for all experts")
    ap.add_argument("--ngram", default="skip", choices=["skip", "copy"])
    ap.add_argument("--act-order", action="store_true", help="GPTQ act-order with static group scales")
    ap.add_argument("--asym", action="store_true", help="asymmetric int4 experts (zero point per group)")
    ap.add_argument("--diag-only", action="store_true", help="only the --variant-layers diagnostics, write nothing")
    ap.add_argument("--rotate", type=int, default=0, help="Hadamard-rotate expert inputs in blocks of N (0 = off)")
    ap.add_argument("--holdout", type=int, default=0, help="hold every N-th calibration token out of the Hessians")
    ap.add_argument("--variant-layers", default="", help="layers where RTN / damp 0.1 / act-order are also scored")
    ap.add_argument("--calib-ngram-nvfp4", help="calibrate with this NVFP4 table (fits in RAM; it is what is served)")
    args = ap.parse_args()

    from transformers import AutoConfig
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M
    from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask

    dev = torch.device("cuda")
    os.makedirs(args.out, exist_ok=True)
    cfg = AutoConfig.from_pretrained(args.model)
    tcfg = cfg.text_config
    tcfg._attn_implementation = "sdpa"
    store = TensorStore(args.model)
    pre = "model.language_model."
    wr = ShardWriter(args.out)
    G = args.group
    log = open(os.path.join(args.out, "quant_log.jsonl"), "w")
    done = set()

    global VARIANT_LAYERS
    VARIANT_LAYERS = {int(x) for x in args.variant_layers.split(",") if x}
    seqs = [torch.tensor(json.loads(l)["ids"][: args.max_len]) for l in open(args.calib)]
    print(f"calibration: {len(seqs)} sequences, {sum(len(s) for s in seqs)} tokens", flush=True)

    with torch.device("meta"):
        model = M.Qwen4MoeTextModel(tcfg)
    rot = M.Qwen4MoeTextRotaryEmbedding(config=tcfg).to(dev)
    pl = [i for i, l in enumerate(model.layers) if l.ple is not None][0]
    _np = f"{pre}layers.{pl}.ple.ple_embedding.ngram_embedding"
    ngram = NgramNvfp4Rows(args.calib_ngram_nvfp4, _np) if args.calib_ngram_nvfp4 else NgramRows(store, _np)

    class DiskEmbedding(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.empty(0)  # transformers reads .weight.device: keep lookups on the host

        def forward(self, ids):
            return ngram.gather(ids).to(ids.device)

    hidden, extras = [], []
    if not args.rtn_only:
        emb = store.get(f"{pre}embed_tokens.weight").to(dev)
        for s in seqs:
            x = emb[s.to(dev)].unsqueeze(0)
            pos = torch.arange(x.shape[1], device=dev).view(1, 1, -1).expand(3, 1, -1)
            cos, sin = rot(x, pos)
            mk = {"config": tcfg, "inputs_embeds": x, "attention_mask": None, "cache": None}
            hidden.append(x.repeat(1, 1, tcfg.hc_count).cpu().pin_memory())
            extras.append({"pos": (cos.cpu(), sin.cpu()), "cm": create_compression_mask(**mk),
                           "rm": create_recurrent_attention_mask(**mk)})
        del emb

    t_start = time.time()
    for li, layer in enumerate(model.layers):
        t0 = time.time()
        lp = f"{pre}layers.{li}."
        skip = ("ngram_embedding.shard_",) if layer.ple is not None else ()
        if layer.ple is not None:
            layer.ple.ple_embedding.ngram_embedding = DiskEmbedding()
        materialize(layer, store, lp, dev, skip=skip)
        moe = layer.mlp
        E = moe.experts.gate_up_proj.shape[0]
        I = moe.experts.down_proj.shape[2]
        counts = torch.zeros(E, dtype=torch.long, device=dev)
        if not args.rtn_only:
            H_gu = torch.zeros(E, tcfg.hidden_size, tcfg.hidden_size, device=dev)
            H_d = torch.zeros(E, I, I, device=dev)
            gup = moe.experts.gate_up_proj

            stash = []

            def hook(mod, inp, out):
                stash.append(inp[0].reshape(-1, inp[0].shape[-1]).detach().to(torch.bfloat16))
            hnd = moe.register_forward_hook(hook)
            with torch.no_grad():
                for si, s in enumerate(seqs):
                    h = hidden[si].to(dev, non_blocking=True)
                    e_ = extras[si]
                    cos, sin = (t.to(dev) for t in e_["pos"])
                    out = layer(h, position_embeddings=(cos, sin), attention_mask=e_["cm"], conv_mask=e_["rm"],
                                cache=None, ple_input_ids=s.to(dev).unsqueeze(0))
                    hidden[si] = out.cpu().pin_memory()
                X = torch.cat(stash)
                stash.clear()
                logits = torch.nn.functional.linear(X, moe.gate.weight).float()
                topi = torch.topk(logits, tcfg.num_experts_per_tok, dim=-1).indices
                ho = None
                if args.holdout:  # every N-th token is held out of the Hessians to measure generalisation
                    ho = (torch.arange(X.shape[0], device=dev) % args.holdout) == 0
                for e in range(E):
                    rows = (topi == e).any(-1)
                    if ho is not None:
                        rows &= ~ho
                    xe = X[rows]
                    counts[e] = xe.shape[0]
                    if xe.shape[0] == 0:
                        continue
                    xf = xe.float()
                    H_gu[e] = xf.T @ xf
                    gu = (xe @ gup[e].T).float()
                    a = torch.nn.functional.silu(gu[:, :I]) * gu[:, I:]
                    H_d[e] = a.T @ a
                del logits
            hnd.remove()
        # --- quantize this layer's routed experts
        xp = f"{lp}mlp.experts"
        stats = {"layer": li, "tokens_min": int(counts.min()), "tokens_median": int(counts.median()),
                 "rtn_experts": 0}
        def ho_err(deq, W, e0, proj):
            """held-out output error sum ||D x||^2, ||W x||^2 over the held-out tokens routed to these experts."""
            num = den = 0.0
            for j in range(deq.shape[0]):
                r = (topi == e0 + j).any(-1) & ho
                xh = X[r]
                if xh.shape[0] == 0:
                    continue
                if proj == "gate_up":
                    inp = xh.float()
                else:
                    g_ = (xh @ moe.experts.gate_up_proj[e0 + j].T).float()
                    inp = torch.nn.functional.silu(g_[:, :I]) * g_[:, I:]
                num += ((inp @ (deq[j] - W[j]).T) ** 2).sum().item()
                den += ((inp @ W[j].T) ** 2).sum().item()
            return num, den

        def add(key, nd):
            acc = stats.setdefault(key, [0.0, 0.0])
            acc[0] += nd[0]
            acc[1] += nd[1]

        def deq_of(Q, S, shape):
            return (Q.float().reshape(*Q.shape[:2], -1, G) * S.unsqueeze(-1)).reshape(shape)

        variants = li in VARIANT_LAYERS and not args.rtn_only and args.holdout and not args.rotate
        if args.diag_only and not variants:
            H_gu = H_d = None
            layer.to("meta")
            torch.cuda.empty_cache()
            print(f"layer {li:2d} {time.time() - t0:5.1f}s forward only (diag)", flush=True)
            X = topi = ho = None
            continue
        for proj in ("gate_up", "down"):
            Wall = (moe.experts.gate_up_proj if proj == "gate_up" else moe.experts.down_proj).detach()
            for e0 in range(0, E, 32):
                e1 = min(E, e0 + 32)
                W = Wall[e0:e1].float()
                W_orig, Rk = W, None
                if args.rotate:  # quantize W @ R; the server rotates the matching activation (patch 0008)
                    Rk = rot_matrix(W.shape[2], args.rotate, W.device)
                    W = W @ Rk
                if args.rtn_only:
                    S, Z = rtn_params(W, 4, G, args.asym)
                    Q = quant_with_params(W, S, Z, 4, G)
                else:
                    Hs = (H_gu if proj == "gate_up" else H_d)[e0:e1]
                    if Rk is not None:
                        Hs = Rk.t() @ Hs @ Rk
                    Q, S, Z = gptq_batched(W, Hs, 4, G, damp=args.damp, act_order=args.act_order, asym=args.asym)
                    few = (counts[e0:e1] < args.min_tokens).nonzero().flatten().tolist()
                    for j in few:  # too little data: RTN
                        sj, zj = rtn_params(W[j:j + 1], 4, G, args.asym)
                        S[j] = sj[0]
                        if Z is not None:
                            Z[j] = zj[0]
                        Q[j] = quant_with_params(W[j:j + 1], sj, zj, 4, G)[0]
                    stats["rtn_experts"] += len(few) if proj == "gate_up" else 0
                deq = dequant(Q, S, Z, G)
                if Rk is not None:  # statistics in the original space
                    deq, W = deq @ Rk.t(), W_orig
                if args.holdout and not args.rtn_only:
                    add(f"ho_{proj}", ho_err(deq, W, e0, proj))
                if variants:
                    few = (counts[e0:e1] < args.min_tokens).nonzero().flatten().tolist()
                    Sr = rtn_scales(W, 4, G)
                    Sa, Za = rtn_params_asym(W, 4, G)
                    alts = {"rtn": (quant_with_scales(W, Sr, 4, G), Sr, None),
                            "rtn_asym": (quant_with_params(W, Sa, Za, 4, G), Sa, Za),
                            "damp0.1": gptq_batched(W, Hs, 4, G, damp=0.1),
                            "actorder": gptq_batched(W, Hs, 4, G, damp=args.damp, act_order=True),
                            "asym": gptq_batched(W, Hs, 4, G, damp=args.damp, asym=True)}
                    # incoherence: quantize W @ R with the rotated Hessian R^T H R, measure in the original space
                    R = hadamard(W.shape[2], W.device)
                    Wr = W @ R
                    Hr = R.t() @ Hs @ R
                    Qh, Sh, Zh = gptq_batched(Wr, Hr, 4, G, damp=args.damp, asym=True)
                    Sra, Zra = rtn_params_asym(Wr, 4, G)
                    # block-diagonal: a 128x128 Hadamard inside every quantization group (cheap to apply online)
                    Rb = torch.block_diag(*[hadamard(G, W.device)] * (W.shape[2] // G))
                    Wb = W @ Rb
                    Qb, Sb, Zb = gptq_batched(Wb, Rb.t() @ Hs @ Rb, 4, G, damp=args.damp, asym=True)
                    rot = {"had_asym": dequant(Qh, Sh, Zh, G) @ R.t(),
                           "had_rtn_asym": dequant(quant_with_params(Wr, Sra, Zra, 4, G), Sra, Zra, G) @ R.t(),
                           "had128_asym": dequant(Qb, Sb, Zb, G) @ Rb.t()}
                    for vn, dq in rot.items():
                        add(f"hov_{proj}_{vn}", ho_err(dq, W, e0, proj))
                    for vn, (Qv, Sv, Zv) in alts.items():
                        for j in few:
                            if Zv is None:
                                Sv[j] = Sr[j]
                                Qv[j] = quant_with_scales(W[j:j + 1], Sr[j:j + 1], 4, G)[0]
                            else:
                                Sv[j], Zv[j] = Sa[j], Za[j]
                                Qv[j] = quant_with_params(W[j:j + 1], Sa[j:j + 1], Za[j:j + 1], 4, G)[0]
                        add(f"hov_{proj}_{vn}", ho_err(dequant(Qv, Sv, Zv, G), W, e0, proj))
                rel = ((deq - W).norm() / W.norm()).item()
                stats.setdefault(f"rel_rmse_{proj}", [])
                stats[f"rel_rmse_{proj}"].append(round(rel, 5))
                if not args.rtn_only:  # output error on the calibration activations: tr(D H D^T) / tr(W H W^T)
                    Hs0 = (H_gu if proj == "gate_up" else H_d)[e0:e1]
                    Dm = deq - W
                    stats.setdefault(f"herr_{proj}", [0.0, 0.0])
                    stats[f"herr_{proj}"][0] += (torch.bmm(Dm, Hs0) * Dm).sum().item()
                    stats[f"herr_{proj}"][1] += (torch.bmm(W, Hs0) * W).sum().item()
                for j in range(0 if args.diag_only else e1 - e0):
                    e = e0 + j
                    if proj == "gate_up":
                        add_expert_tensors(wr, xp, e, "gate_proj", Q[j, :I], S[j, :I], (I, W.shape[2]),
                                           None if Z is None else Z[j, :I])
                        add_expert_tensors(wr, xp, e, "up_proj", Q[j, I:], S[j, I:], (I, W.shape[2]),
                                           None if Z is None else Z[j, I:])
                    else:
                        add_expert_tensors(wr, xp, e, "down_proj", Q[j], S[j], tuple(W.shape[1:]),
                                           None if Z is None else Z[j])
        done.update({f"{xp}.gate_up_proj", f"{xp}.down_proj"})
        log.write(json.dumps(stats) + "\n"); log.flush()
        if not args.rtn_only:
            del H_gu, H_d
        layer.to("meta")
        torch.cuda.empty_cache()
        print(f"layer {li:2d} {time.time() - t0:5.1f}s tokens/expert min {stats['tokens_min']} median "
              f"{stats['tokens_median']} rtn {stats['rtn_experts']} relrmse gu {statistics_mean(stats, 'gate_up'):.4f}"
              f" d {statistics_mean(stats, 'down'):.4f}"
              + "".join(f" {k} {v[0] / max(v[1], 1e-30):.5f}" for k, v in stats.items()
                        if k.startswith(("herr_", "ho_", "hov_"))), flush=True)
        X = topi = ho = None
        if args.diag_only and li >= max(VARIANT_LAYERS):
            print("diag-only: done", flush=True)
            return

    # --- MTP experts: RTN
    for proj in ("gate_up_proj", "down_proj"):
        name = f"mtp.layers.0.mlp.experts.{proj}"
        Wall = store.get(name).to(dev)
        I = 512
        for e0 in range(0, Wall.shape[0], 32):
            W = Wall[e0:e0 + 32].float()
            if args.rotate:
                W = W @ rot_matrix(W.shape[2], args.rotate, W.device)
            S, Z = rtn_params(W, 4, G, args.asym)
            Q = quant_with_params(W, S, Z, 4, G)
            zs = (lambda j, sl=slice(None): None if Z is None else Z[j, sl])
            for j in range(W.shape[0]):
                e = e0 + j
                if proj == "gate_up_proj":
                    add_expert_tensors(wr, "mtp.layers.0.mlp.experts", e, "gate_proj", Q[j, :I], S[j, :I], (I, W.shape[2]),
                                       zs(j, slice(None, I)))
                    add_expert_tensors(wr, "mtp.layers.0.mlp.experts", e, "up_proj", Q[j, I:], S[j, I:], (I, W.shape[2]),
                                       zs(j, slice(I, None)))
                else:
                    add_expert_tensors(wr, "mtp.layers.0.mlp.experts", e, "down_proj", Q[j], S[j], tuple(W.shape[1:]),
                                       zs(j))
        done.add(name)
        del Wall

    # --- everything else
    for name in sorted(store.idx):
        if name in done:
            continue
        if ".ngram_embedding.shard_" in name and args.ngram == "skip":
            continue
        t = store.get(name)
        if args.rotate and ROT_INPUT_RE.search(name) and ".visual." not in name and t.dim() == 2:
            t = (t.to(dev).float() @ rot_matrix(t.shape[1], args.rotate, dev)).to(t.dtype).cpu()
        if args.dense == "int8" and DENSE_RE.search(name) and t.dim() == 2:
            q, s = int8_channel(t.to(dev))
            base = name[: -len(".weight")]
            wr.add(base + ".weight_packed", pack_int(q, 8))
            wr.add(base + ".weight_scale", s)
            wr.add(base + ".weight_shape", torch.tensor(list(t.shape), dtype=torch.int64))
        else:
            wr.add(name, t)
    wr.finish()

    # --- config
    cfgj = json.load(open(os.path.join(args.model, "config.json")))
    groups = {"group_0": {"targets": ["re:.*\\.experts\\.\\d+\\.(gate_proj|up_proj|down_proj)$"],
                          "weights": {"num_bits": 4, "type": "int", "symmetric": not args.asym, "strategy": "group",
                                      "group_size": G, "dynamic": False, "actorder": None, "observer": "mse"},
                          "input_activations": None, "output_activations": None, "format": "pack-quantized"}}
    if args.dense == "int8":
        groups["group_1"] = {"targets": ["re:.*\\.linear_attn\\.(in_proj_qkv|in_proj_z|out_proj)$",
                                         "re:.*\\.self_attn\\.(q_proj|k_proj|v_proj|o_proj)$",
                                         "re:.*\\.shared_expert\\.(gate_proj|up_proj|down_proj)$"],
                             "weights": {"num_bits": 8, "type": "int", "symmetric": True, "strategy": "channel",
                                         "group_size": None, "dynamic": False, "actorder": None,
                                         "observer": "minmax"},
                             "input_activations": None, "output_activations": None, "format": "pack-quantized"}
    cfgj["quantization_config"] = {"quant_method": "compressed-tensors", "format": "pack-quantized",
                                   "quantization_status": "compressed", "config_groups": groups,
                                   "ignore": ["lm_head", "re:.*embed_tokens.*", "re:.*visual.*", "re:.*mlp\\.gate$",
                                              "re:.*hyper_connection.*", "re:.*\\.ple\\..*", "re:.*indexer.*",
                                              "re:.*in_proj_a$", "re:.*in_proj_b$", "re:.*shared_expert_gate$",
                                              "re:^mtp\\.fc_.*"],
                                   "kv_cache_scheme": None, "sparsity_config": {}}
    if args.rotate:  # patch 0008 rotates the MoE input and the routed experts' intermediate in blocks of this size
        cfgj["quantization_config"]["rtx_hadamard"] = args.rotate
    json.dump(cfgj, open(os.path.join(args.out, "config.json"), "w"), indent=2)
    for f in os.listdir(args.model):
        if f.endswith((".json", ".py", ".jinja", ".model", ".md", ".txt")) and f not in (
                "config.json", "model.safetensors.index.json"):
            shutil.copy(os.path.join(args.model, f), args.out)
    if os.path.isdir(os.path.join(args.model, "tokenizer-compat")):
        shutil.copytree(os.path.join(args.model, "tokenizer-compat"), os.path.join(args.out, "tokenizer-compat"),
                        dirs_exist_ok=True)
    print(f"done in {time.time() - t_start:.0f}s -> {args.out}", flush=True)


def statistics_mean(stats, proj):
    v = stats.get(f"rel_rmse_{proj}", [0])
    return sum(v) / len(v)


if __name__ == "__main__":
    main()
