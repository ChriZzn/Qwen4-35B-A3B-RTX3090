"""Quality of KV cache formats: the original model layer by layer (quality/ref_logits.py), every format as one entry of the batch, so all of them
share one pass over the weights. KL is taken against BF16 weights + BF16 KV over its top-1000 tokens plus the rest."""
import argparse, inspect, json, math, os, sys, textwrap, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import kv_formats as F, ref_logits as R
from safetensors import safe_open  # noqa: F401

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--data", nargs="+", required=True); ap.add_argument("--formats", default="bf16,fp8,nvfp4,rot_nvfp4,rot4,rot3")
ap.add_argument("--override-ckpt"); ap.add_argument("--ngram-nvfp4"); ap.add_argument("--ref"); ap.add_argument("--save-ref"); ap.add_argument("--out", required=True)
ap.add_argument("--dump", help="save Q, K, V [tokens, heads, 256] of every attention call"); ap.add_argument("--device", default="cuda"); ap.add_argument("--layers", type=int, default=0); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--max-len", type=int, default=1 << 30)
a = ap.parse_args(); dev = torch.device(a.device); names = a.formats.split(",")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8"); torch.use_deterministic_algorithms(True, warn_only=True)
if a.override_ckpt: R.OVERRIDE["ckpt"] = R.PackedCkpt(a.override_ckpt, False, None)
from transformers import AutoConfig
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen4_moe import modeling_qwen4_moe as M
from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
orig, calls = ALL_ATTENTION_FUNCTIONS["sdpa"], [0]
cur, dumped = names, []


def attn(module, q, k, v, *x, **kw):
    assert q.shape[0] == len(cur) and k.shape[-1] == 256, (q.shape, k.shape); calls[0] += 1
    if a.dump: dumped.append(tuple(t[0].transpose(0, 1).cpu().clone() for t in (q, k, v))); torch.save(dumped, a.dump)
    q, k, v = (torch.stack([F.simulate(n, t[i], r) for i, n in enumerate(cur)]) for r, t in (("q", q), ("k", k), ("v", v)))
    mask, x = x[0], x[1:]  # in pieces of 512 queries: the whole matrix of an 8k text does not fit
    return torch.cat([orig(module, q[:, :, i:i + 512], k, v, mask[..., i:i + 512, :], *x, **kw)[0] for i in range(0, q.shape[2], 512)], 1), None


ALL_ATTENTION_FUNCTIONS["sdpa"] = attn
# transformers expands k over all T queries here (48 GiB for 6 x 8k); the same product as one batched matmul
src = textwrap.dedent(inspect.getsource(M.Qwen4MoeTextQSAIndexer.forward)); old = "scores = torch.matmul(q.float(), k.transpose(-1, -2).float().unsqueeze(1))"; assert src.count(old) == 1
src = src[src.index("def forward"):].replace(old, "scores = torch.bmm(q.float().flatten(1, 2), k.transpose(-1, -2).float()).unflatten(1, (q.shape[1], q.shape[2]))")
ns = {}; exec(src, M.__dict__, ns); M.Qwen4MoeTextQSAIndexer.forward = ns["forward"]
cfg = AutoConfig.from_pretrained(a.model, trust_remote_code=False).text_config; cfg._attn_implementation = "sdpa"; store = R.TensorStore(a.model)
seqs = [(f, json.loads(l)) for f in a.data for l in open(f)]; seqs = seqs[:a.limit] if a.limit else seqs
ids = [torch.tensor(r["ids"][:a.max_len]) for _, r in seqs]; tags = [(os.path.basename(f), r["domain"]) for f, r in seqs]
print(len(ids), "sequences", sum(map(len, ids)), "tokens, formats", names, flush=True)
with torch.device("meta"): model = M.Qwen4MoeTextModel(cfg)
rot = M.Qwen4MoeTextRotaryEmbedding(config=cfg).to(dev); pre = "model.language_model."
pl = next(i for i, l in enumerate(model.layers) if l.ple is not None); np_ = f"{pre}layers.{pl}.ple.ple_embedding.ngram_embedding"
ngram = R.NgramNvfp4Rows(a.ngram_nvfp4, np_) if a.ngram_nvfp4 else R.NgramRows(store, np_)


class Disk(torch.nn.Module):
    def __init__(self): super().__init__(); self.weight = torch.empty(0)
    def forward(self, i): return ngram.gather(i[:1]).to(i.device).expand(i.shape[0], *[-1] * (i.dim() if i.dim() > 1 else 1))


emb = store.get(f"{pre}embed_tokens.weight"); hid, extra = [], []
for s in ids:
    x = emb[s].unsqueeze(0).expand(len(names), -1, -1).to(dev); pos = torch.arange(len(s), device=dev).view(1, 1, -1).expand(3, 1, -1)
    kw = {"config": cfg, "inputs_embeds": x, "attention_mask": None, "cache": None}
    extra.append((rot(x[:1], pos), create_compression_mask(**kw), create_recurrent_attention_mask(**kw))); hid.append(x.repeat(1, 1, cfg.hc_count).cpu())
del emb; t0 = time.time()
for li, layer in enumerate(model.layers[:a.layers or None]):
    t = time.time(); ple = layer.ple is not None
    if ple: layer.ple.ple_embedding.ngram_embedding = Disk()
    R.materialize(layer, store, f"{pre}layers.{li}.", dev, skip=("ngram_embedding.shard_",) if ple else ())
    with torch.no_grad():
        for i, s in enumerate(ids):
            (c, sn), cm, rm = extra[i]
            hid[i] = layer(hid[i].to(dev), position_embeddings=(c, sn), attention_mask=cm, conv_mask=rm, cache=None, ple_input_ids=s.to(dev).unsqueeze(0).expand(len(names), -1)).cpu()
    layer.to("meta")
    if dev.type == "cuda": torch.cuda.empty_cache()
    print(f"layer {li} ({layer.layer_type}) {time.time() - t:.1f}s, spread of the formats {float((hid[-1].float() - hid[-1][:1].float()).abs().mean()):.2e}", flush=True)
print("attention calls", calls[0], flush=True); mixer = R.materialize(model.hyper_connection_mixer, store, f"{pre}hyper_connection_mixer.", dev); head = store.get("lm_head.weight").to(dev)
ref = torch.load(a.ref) if a.ref else None; save, rows = [], []
with torch.no_grad():
    for i, s in enumerate(ids):
        sr = []
        for c0 in range(0, len(s) - 1, 128):
            lp = []
            for b in range(len(names)): lp.append(torch.log_softmax((mixer(hid[i][b:b + 1, c0:c0 + 128].to(dev))[0] @ head.T).float(), -1))
            n = min(128, len(s) - 1 - c0); tgt = s[c0 + 1:c0 + 1 + n].to(dev)
            if ref: ti, tl, nr = (z[c0:c0 + n].to(dev) for z in ref[i])
            else: tl, ti = lp[names.index("bf16")][:n].topk(1000, -1); nr = -lp[names.index("bf16")][:n].gather(1, tgt[:, None])[:, 0]
            sr.append((ti.int().cpu(), tl.cpu(), nr.cpu())); p = tl.float().exp(); ra = (1 - p.sum(-1)).clamp(min=1e-12)
            for b, name in enumerate(names):
                q = lp[b][:n].gather(1, ti.long()); rb = (1 - q.exp().sum(-1)).clamp(min=1e-12)
                kl = ((p * (tl.float() - q)).sum(-1) + ra * (ra.log() - rb.log())).clamp(min=0); top = q[:, 0] >= lp[b][:n].amax(-1)  # BF16 logits tie often: a tie counts as agreement
                rows.append((name, *tags[i], c0, kl.sum().item(), top.sum().item(), (-lp[b][:n].gather(1, tgt[:, None])[:, 0] - nr).sum().item(), ((p[:, 0] >= 0.9) & ~top).sum().item(), (p[:, 0] >= 0.9).sum().item(), n))
        save.append(tuple(torch.cat(z) for z in zip(*sr)))
if a.save_ref: torch.save(save, a.save_ref)
json.dump(rows, open(a.out, "w"))
for part in sorted({r[1] for r in rows}) + ["late"]:
    print(f"== {part if part != 'late' else 'positions from 2,048 on (sparse selection active)'}")
    for name in names:
        r = [x for x in rows if x[0] == name and (x[1] == part or (part == "late" and x[3] >= 2048))]; N = sum(x[9] for x in r)
        if N: print(f"  {name:10s} {F.BITS[name]:6.3f} bits  KL {sum(x[4] for x in r) / N:.5f}  top-1 {sum(x[5] for x in r) / N:.4%}  dNLL {sum(x[6] for x in r) / N:+.5f}  sure-flip {sum(x[7] for x in r) / max(1, sum(x[8] for x in r)):.4%}  n={N}")
print(f"done in {time.time() - t0:.0f}s")
