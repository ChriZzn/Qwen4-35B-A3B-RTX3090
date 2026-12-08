#!/usr/bin/env python3
"""BF16 reference log-probabilities for Qwen4-35B-A3B on one 24 GB GPU, by streaming layers from disk.

The text model is built on the meta device; each decoder layer is materialized on the GPU with its BF16 weights,
every eval sequence goes through it, and it is freed. The n-gram (PLE) table (41 GB) is never loaded: its rows are
gathered from the safetensors files through numpy memmaps. Activations between layers stay in pinned host memory
(8192 values per token: the 4 hyper-connection streams).

Output (.pt): for every sequence: token ids, and per position (predicting token t+1 from prefix ..t):
  - nll of the true next token (fp32)
  - top-K ids (int32) and log-probs (fp16) of the full-vocab distribution (K = --topk, default 1000)

    python ref_logits.py --model models/Qwen4-35B-A3B --data eval.jsonl --out ref.pt
eval.jsonl: one {"ids": [...]} or {"text": "..."} per line (texts are tokenized with tokenizer-compat).
"""
import argparse, json, math, os, re, struct, sys, time

import numpy as np
import torch
from safetensors import safe_open

torch.backends.cuda.matmul.allow_tf32 = False


def load_index(model_dir):
    idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
    return idx


class TensorStore:
    """Reads tensors by name from the sharded checkpoint (safe_open per shard, cached handles)."""

    def __init__(self, model_dir):
        self.dir = model_dir
        self.idx = load_index(model_dir)
        self.handles = {}

    def _h(self, f):
        if f not in self.handles:
            self.handles[f] = safe_open(os.path.join(self.dir, f), framework="pt", device="cpu")
        return self.handles[f]

    def get(self, name):
        return self._h(self.idx[name]).get_tensor(name)

    def names(self, prefix):
        return [k for k in self.idx if k.startswith(prefix)]


class NgramRows:
    """memmap views of ngram_embedding.shard_{i}.weight ([rows_per_shard, 128] bf16) inside the safetensors files."""

    def __init__(self, store, prefix):
        self.views = []
        i = 0
        while f"{prefix}.shard_{i}.weight" in store.idx:
            name = f"{prefix}.shard_{i}.weight"
            path = os.path.join(store.dir, store.idx[name])
            with open(path, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                hdr = json.loads(fh.read(n))
            meta = hdr[name]
            assert meta["dtype"] == "BF16", meta
            a, b = meta["data_offsets"]
            rows, dim = meta["shape"]
            mm = np.memmap(path, dtype=np.uint16, mode="r", offset=8 + n + a, shape=(rows, dim))
            self.views.append(mm)
            i += 1
        self.rows_per_shard = self.views[0].shape[0]
        self.dim = self.views[0].shape[1]
        self.total = sum(v.shape[0] for v in self.views)
        print(f"ngram table: {len(self.views)} shards x {self.rows_per_shard} rows x {self.dim}", flush=True)

    def gather(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.reshape(-1).cpu().numpy().astype(np.int64)
        out = np.empty((flat.size, self.dim), dtype=np.uint16)
        shard = flat // self.rows_per_shard
        off = flat % self.rows_per_shard
        for s in np.unique(shard):
            m = shard == s
            out[m] = self.views[s][off[m]]
        t = torch.from_numpy(out).view(torch.bfloat16)
        return t.reshape(*ids.shape, self.dim)


OVERRIDE = {"fq": None, "files": [], "ckpt": None, "gguf": None}


class GGUFExperts:
    """Routed experts dequantized from a llama.cpp GGUF (blk.{i}.ffn_{gate,up,down}_exps), fused like the release."""

    def __init__(self, path):
        import gguf
        self.gguf = gguf
        self.r = gguf.GGUFReader(path)
        self.t = {t.name: t for t in self.r.tensors}
        print(f"gguf: {len(self.t)} tensors from {path}", flush=True)

    def _deq(self, name):
        t = self.t[name]
        a = self.gguf.quants.dequantize(t.data, t.tensor_type)
        return torch.from_numpy(np.ascontiguousarray(a)).to(torch.bfloat16)

    def get(self, name, ref):
        import re as _re
        m = _re.search(r"layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$", name)
        if not m or name.startswith("mtp."):
            return None
        i, kind = int(m.group(1)), m.group(2)
        if kind == "gate_up_proj":
            out = torch.cat([self._deq(f"blk.{i}.ffn_gate_exps.weight"), self._deq(f"blk.{i}.ffn_up_exps.weight")], 1)
        else:
            out = self._deq(f"blk.{i}.ffn_down_exps.weight")
        assert out.shape == ref.shape, (name, out.shape, ref.shape)
        return out


class PackedCkpt:
    """Dequantizes a gptq_convert.py checkpoint (compressed-tensors pack-quantized) back to BF16 tensors named like the
    original checkpoint: fused `mlp.experts.gate_up_proj` / `down_proj` and INT8 dense `*.weight`."""

    def __init__(self, d, experts_only=False, only_proj=None):
        self.store = TensorStore(d)
        cfg = json.load(open(os.path.join(d, "config.json")))
        self.rot = int(cfg.get("quantization_config", {}).get("rtx_hadamard", 0) or 0)
        self.experts_only = experts_only
        self.only_proj = only_proj  # "gate_up" | "down" | None: quantize only that half of the experts

    def unrotate(self, w):
        """checkpoint weights quantized as W @ R (block Hadamard over the input dim) -> W"""
        if not self.rot:
            return w
        k = w.shape[-1]
        b = min(self.rot, k)
        h = torch.ones(1, 1)
        while h.shape[0] < b:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        h = h / b ** 0.5
        return (w.float().reshape(*w.shape[:-1], k // b, b) @ h.t()).reshape(w.shape)

    @staticmethod
    def nibbles(packed, bits):
        """int32 [R, C] -> unsigned values [R, C * 32/bits], little-endian within each int32"""
        per = 32 // bits
        p = packed.to(torch.int64) & 0xFFFFFFFF
        return torch.stack([(p >> (bits * i)) & ((1 << bits) - 1) for i in range(per)], -1).reshape(packed.shape[0], -1)

    @classmethod
    def unpack(cls, packed, scale, shape, bits, zero=None):
        q = cls.nibbles(packed, bits)[:, : shape[1]] - (1 << (bits - 1))
        g = shape[1] // scale.shape[1]
        qg = q.float().reshape(shape[0], -1, g)
        if zero is not None:  # [N/8, K/G] packed along N, unsigned zero points: w = (q_u - z) * s
            z = cls.nibbles(zero.t().contiguous(), bits).t()[: shape[0]]
            qg = qg + (1 << (bits - 1)) - z.float().unsqueeze(-1)
        return (qg * scale.float().unsqueeze(-1)).reshape(shape)

    def get(self, name, ref):
        st = self.store
        if name.endswith("mlp.experts.gate_up_proj") or name.endswith("mlp.experts.down_proj"):
            if self.only_proj and not name.endswith(f"experts.{self.only_proj}_proj"):
                return None
            base = name.rsplit(".", 1)[0]
            projs = ["gate_proj", "up_proj"] if name.endswith("gate_up_proj") else ["down_proj"]
            out = []
            for e in range(ref.shape[0]):
                parts = []
                for pj in projs:
                    k = f"{base}.{e}.{pj}"
                    shape = tuple(st.get(k + ".weight_shape").tolist())
                    zp = st.get(k + ".weight_zero_point") if (k + ".weight_zero_point") in st.idx else None
                    parts.append(self.unpack(st.get(k + ".weight_packed"), st.get(k + ".weight_scale"), shape, 4, zp))
                out.append(torch.cat(parts, 0))
            w = torch.stack(out)
            return self.unrotate(w).to(ref.dtype)
        k = name[: -len(".weight")] if name.endswith(".weight") else None
        if self.experts_only:
            return None
        if k and (k + ".weight_packed") in st.idx:
            shape = tuple(st.get(k + ".weight_shape").tolist())
            packed = st.get(k + ".weight_packed")
            bits = 8 if packed.shape[1] * 4 == shape[1] else 4
            w = self.unpack(packed, st.get(k + ".weight_scale"), shape, bits)
            if re.search(r"\.mlp\.shared_expert\.(gate_proj|up_proj)$", k):
                w = self.unrotate(w)
            return w.to(ref.dtype)
        return None


def fake_quant_int(w, bits, group, mse=True):
    """Symmetric round-to-nearest over groups of the last dim, scale chosen by an MSE clip search (bf16 scales)."""
    shape = w.shape
    wg = w.float().reshape(*shape[:-1], shape[-1] // group, group)
    qmax, qmin = 2 ** (bits - 1) - 1, -(2 ** (bits - 1))
    base = torch.maximum(wg.amax(-1, keepdim=True).clamp(min=0) / qmax,
                         (-wg.amin(-1, keepdim=True)).clamp(min=0) / -qmin).clamp(min=1e-12)
    best_e = best_s = None
    for p in ([1.0, 0.95, 0.9, 0.85, 0.8, 0.75] if mse else [1.0]):
        sc = (base * p).to(torch.bfloat16).float()
        e = ((torch.clamp(torch.round(wg / sc), qmin, qmax) * sc - wg) ** 2).sum(-1, keepdim=True)
        if best_e is None:
            best_e, best_s = e, sc
        else:
            m = e < best_e
            best_e, best_s = torch.where(m, e, best_e), torch.where(m, sc, best_s)
    return (torch.clamp(torch.round(wg / best_s), qmin, qmax) * best_s).reshape(shape).to(w.dtype)


def apply_override(name, t):
    if OVERRIDE["gguf"] is not None:
        r = OVERRIDE["gguf"].get(name, t)
        if r is not None:
            return r
    if OVERRIDE["ckpt"] is not None:
        r = OVERRIDE["ckpt"].get(name, t)
        if r is not None:
            return r
    for f in OVERRIDE["files"]:
        if name in f.keys():
            return f.get_tensor(name).to(t.dtype)
    fq = OVERRIDE["fq"]
    if fq and ".mlp.experts." in name and t.dim() == 3:
        bits, group = fq
        out = torch.empty_like(t)
        for e0 in range(0, t.shape[0], 32):
            out[e0:e0 + 32] = fake_quant_int(t[e0:e0 + 32].cuda(), bits, group).cpu()
        return out
    return t


class NgramNvfp4Rows:
    """Rows of an NVFP4 table written by quant/ngram_nvfp4.py, decoded like vLLM's _lookup_nvfp4_ple_embedding_kernel."""

    E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)

    def __init__(self, d, prefix):
        idx = json.load(open(os.path.join(d, "ngram_index.json")))
        self.w, self.s = [], []
        i = 0
        while f"{prefix}.shard_{i}.weight" in idx:
            for name, store in ((f"{prefix}.shard_{i}.weight", self.w), (f"{prefix}.shard_{i}.weight_scale", self.s)):
                path = os.path.join(d, idx[name])
                with open(path, "rb") as fh:
                    n = struct.unpack("<Q", fh.read(8))[0]
                    hdr = json.loads(fh.read(n))
                a, _ = hdr[name]["data_offsets"]
                store.append(np.memmap(path, dtype=np.uint8, mode="r", offset=8 + n + a, shape=tuple(hdr[name]["shape"])))
            i += 1
        with safe_open(os.path.join(d, idx[f"{prefix}.weight_scale_2"]), framework="pt") as f:
            self.gs = float(f.get_tensor(f"{prefix}.weight_scale_2"))
        self.rows_per_shard = self.w[0].shape[0]
        e4m3 = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float().numpy()
        self.e4m3 = np.nan_to_num(e4m3)
        print(f"ngram table: NVFP4, {len(self.w)} shards, global scale {self.gs:.3e}", flush=True)

    def gather(self, ids):
        flat = ids.reshape(-1).cpu().numpy().astype(np.int64)
        packed = np.empty((flat.size, 64), dtype=np.uint8)
        scales = np.empty((flat.size, 8), dtype=np.uint8)
        shard, off = flat // self.rows_per_shard, flat % self.rows_per_shard
        for sh in np.unique(shard):
            m = shard == sh
            packed[m] = self.w[sh][off[m]]
            scales[m] = self.s[sh][off[m]]
        codes = np.stack([packed & 0xF, packed >> 4], -1).reshape(flat.size, 128)
        mag = self.E2M1[codes & 7] * np.where(codes & 8, -1.0, 1.0).astype(np.float32)
        vals = mag.reshape(flat.size, 8, 16) * self.e4m3[scales][..., None] * self.gs
        t = torch.from_numpy(vals.reshape(flat.size, 128)).to(torch.bfloat16)
        return t.reshape(*ids.shape, 128)


def materialize(module, store, prefix, device, skip=()):
    """to_empty on device, then load every checkpoint tensor under `prefix` into it."""
    module.to_empty(device=device)
    module.to(dtype=torch.bfloat16)  # meta modules default to fp32 params; the checkpoint and activations are BF16
    sd = {}
    for name in store.names(prefix):
        local = name[len(prefix):]
        if any(s in local for s in skip):
            continue
        sd[local] = apply_override(name, store.get(name))
    missing, unexpected = module.load_state_dict(sd, strict=False, assign=False)
    missing = [m for m in missing if not any(s in m for s in skip)]
    if missing or unexpected:
        print(f"  {prefix}: missing {missing[:8]} unexpected {unexpected[:8]}", flush=True)
    return module


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--topk", type=int, default=1000)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--fq-experts", help="fake-quantize routed experts, e.g. 4:128 (bits:group)")
    ap.add_argument("--override", action="append", default=[], help="safetensors file(s) with replacement tensors")
    ap.add_argument("--ngram-nvfp4", help="read the n-gram rows from this NVFP4 table dir instead of BF16")
    ap.add_argument("--override-ckpt", help="dequantize experts/dense from a gptq_convert.py checkpoint")
    ap.add_argument("--override-gguf", help="routed experts dequantized from a llama.cpp GGUF")
    ap.add_argument("--ckpt-experts-only", action="store_true", help="--override-ckpt: experts only, dense BF16")
    ap.add_argument("--ckpt-only-proj", choices=["gate_up", "down"], help="--override-ckpt: only these expert weights")
    ap.add_argument("--nondeterministic", action="store_true")
    ap.add_argument("--kv-amax", help="write per-layer max |K| and |V| as cached by attention (fp8 KV scales) here")
    args = ap.parse_args()
    kv_amax = {}
    if args.kv_amax:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        _orig_attn = ALL_ATTENTION_FUNCTIONS[args.attn]

        def _attn_with_amax(module, query, key, value, *a, **k):
            e = kv_amax.setdefault(int(getattr(module, "layer_idx", -1)), [0.0, 0.0])
            e[0] = max(e[0], key.detach().abs().amax().item())
            e[1] = max(e[1], value.detach().abs().amax().item())
            return _orig_attn(module, query, key, value, *a, **k)

        ALL_ATTENTION_FUNCTIONS[args.attn] = _attn_with_amax
    if not args.nondeterministic:
        # MoE index_add_ uses atomics: without this two identical runs differ (KL noise floor)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
    if args.fq_experts:
        b, g = args.fq_experts.split(":")
        OVERRIDE["fq"] = (int(b), int(g))
    OVERRIDE["files"] = [safe_open(f, framework="pt", device="cpu") for f in args.override]
    if args.override_ckpt:
        OVERRIDE["ckpt"] = PackedCkpt(args.override_ckpt, args.ckpt_experts_only, args.ckpt_only_proj)
    if args.override_gguf:
        OVERRIDE["gguf"] = GGUFExperts(args.override_gguf)

    from transformers import AutoConfig, PreTrainedTokenizerFast
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M
    from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask

    dev = torch.device("cuda")
    cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=False)
    tcfg = cfg.text_config
    tcfg._attn_implementation = args.attn
    store = TensorStore(args.model)

    # ---- data
    seqs = []
    tok = None
    for line in open(args.data):
        r = json.loads(line)
        if "ids" in r:
            ids = r["ids"]
        else:
            if tok is None:
                tok = PreTrainedTokenizerFast(tokenizer_file=os.path.join(args.model, "tokenizer-compat", "tokenizer.json"))
            ids = tok(r["text"], add_special_tokens=False)["input_ids"]
        seqs.append(torch.tensor(ids[: args.max_len], dtype=torch.long))
    print(f"{len(seqs)} sequences, {sum(len(s) for s in seqs)} tokens", flush=True)

    # ---- model skeleton on meta
    with torch.device("meta"):
        model = M.Qwen4MoeTextModel(tcfg)
    rot = M.Qwen4MoeTextRotaryEmbedding(config=tcfg).to(dev)
    pre = "model.language_model."

    # ---- n-gram rows from disk: patch the embedding lookup
    ple_layers = [i for i, l in enumerate(model.layers) if l.ple is not None]
    assert len(ple_layers) == 1, ple_layers
    pl = ple_layers[0]
    ngram_prefix = f"{pre}layers.{pl}.ple.ple_embedding.ngram_embedding"
    ngram = NgramNvfp4Rows(args.ngram_nvfp4, ngram_prefix) if args.ngram_nvfp4 else NgramRows(store, ngram_prefix)

    class DiskEmbedding(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.empty(0)  # transformers reads .weight.device: keep lookups on the host

        def forward(self, ids):
            return ngram.gather(ids).to(ids.device)

    # ---- embeddings, per sequence -> hidden [T, 8192] in pinned host memory
    emb = store.get(f"{pre}embed_tokens.weight").to(dev)
    hidden, extras = [], []
    for s in seqs:
        x = emb[s.to(dev)].unsqueeze(0)  # [1, T, 2048] bf16
        T = x.shape[1]
        pos = torch.arange(T, device=dev).view(1, 1, -1).expand(3, 1, -1)
        cos, sin = rot(x, pos)
        mask_kwargs = {"config": tcfg, "inputs_embeds": x, "attention_mask": None, "cache": None}
        cm = create_compression_mask(**mask_kwargs)
        rm = create_recurrent_attention_mask(**mask_kwargs)
        hidden.append(x.repeat(1, 1, tcfg.hc_count).cpu().pin_memory())
        extras.append({"pos": (cos.cpu(), sin.cpu()), "cm": cm, "rm": rm})
    del emb
    torch.cuda.empty_cache()

    # ---- layers
    t_all = time.time()
    for li, layer in enumerate(model.layers):
        t0 = time.time()
        skip = ("ngram_embedding.shard_",) if layer.ple is not None else ()
        if layer.ple is not None:
            layer.ple.ple_embedding.ngram_embedding = DiskEmbedding()
        materialize(layer, store, f"{pre}layers.{li}.", dev, skip=skip)
        if layer.ple is not None:  # buffers computed in __init__ that the checkpoint also stores: keep the file's
            pass
        with torch.no_grad():
            for si, s in enumerate(seqs):
                h = hidden[si].to(dev, non_blocking=True)
                e = extras[si]
                cos, sin = (t.to(dev) for t in e["pos"])
                out = layer(h, position_embeddings=(cos, sin), attention_mask=e["cm"], conv_mask=e["rm"], cache=None,
                            ple_input_ids=s.to(dev).unsqueeze(0))
                hidden[si] = out.cpu().pin_memory()
        layer.to("meta")
        torch.cuda.empty_cache()
        print(f"layer {li:2d} ({layer.layer_type}{', ple' if skip else ''}) {time.time() - t0:5.1f}s", flush=True)

    # ---- final mixer + head
    mixer = materialize(model.hyper_connection_mixer, store, f"{pre}hyper_connection_mixer.", dev)
    head = store.get("lm_head.weight").to(dev)
    results = []
    with torch.no_grad():
        for si, s in enumerate(seqs):
            h = mixer(hidden[si].to(dev))[0]  # [T, 2048]
            nll_all, ids_all, lp_all = [], [], []
            for c0 in range(0, h.shape[0], 256):
                logits = (h[c0:c0 + 256] @ head.T).float()
                lp = torch.log_softmax(logits, dim=-1)
                tgt = s[c0 + 1:c0 + 1 + lp.shape[0]].to(dev)
                n = tgt.shape[0]
                nll_all.append(-lp[:n].gather(1, tgt.unsqueeze(1)).squeeze(1).cpu())
                v, i = lp.topk(args.topk, dim=-1)
                ids_all.append(i.int().cpu())
                lp_all.append(v.half().cpu())
            results.append({"ids": s, "nll": torch.cat(nll_all), "top_ids": torch.cat(ids_all)[:-1],
                            "top_lp": torch.cat(lp_all)[:-1]})
    torch.save({"model": args.model, "topk": args.topk, "seqs": results}, args.out)
    if args.kv_amax:
        json.dump({str(k): {"k_amax": v[0], "v_amax": v[1]} for k, v in sorted(kv_amax.items())},
                  open(args.kv_amax, "w"), indent=1)
        print("kv amax:", {k: [round(x, 2) for x in v] for k, v in sorted(kv_amax.items())})
    tot_nll = torch.cat([r["nll"] for r in results])
    print(f"done in {time.time() - t_all:.0f}s: {tot_nll.numel()} targets, mean NLL {tot_nll.mean():.4f}, "
          f"PPL {math.exp(tot_nll.mean()):.3f}", flush=True)


if __name__ == "__main__":
    main()
