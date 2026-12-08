#!/usr/bin/env python3
"""Convert Qwen4-35B-A3B's BF16 n-gram (PLE) table to vLLM's NVFP4 PLE layout (11.5 GB instead of 41 GB).

Per row of 128 values: 64 bytes of E2M1 codes (low nibble = even element) and 8 FP8-E4M3 block scales (16 values
each); one FP32 global scale for the table. value = e2m1(code) * e4m3(scale) * global. Block scales are chosen by a
small MSE search over multipliers of amax/6 (after FP8 rounding), not just amax/6.

Writes `ngram-nvfp4.safetensors`-style shards into --out with the checkpoint names vLLM's loader expects:
  model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight        uint8 [rows, 64]
  model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight_scale  float8_e4m3fn [rows, 8]
  model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale_2          float32 []
and prints the index entries to merge (--index-out writes a JSON {name: file}).

    python ngram_nvfp4.py --model models/Qwen4-35B-A3B --out models/q4-ngram-nvfp4
"""
import argparse, json, os, struct, sys, time

import numpy as np
import torch
from safetensors.torch import save_file

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
MULTS = (1.0, 0.95, 0.9, 0.85, 0.8)


def shard_views(model_dir, prefix):
    idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
    out = []
    i = 0
    while f"{prefix}.shard_{i}.weight" in idx:
        name = f"{prefix}.shard_{i}.weight"
        path = os.path.join(model_dir, idx[name])
        with open(path, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            meta = json.loads(fh.read(n))[name]
        a, _ = meta["data_offsets"]
        out.append(np.memmap(path, dtype=np.uint16, mode="r", offset=8 + n + a, shape=tuple(meta["shape"])))
        i += 1
    return out


def encode_e2m1(x):
    """x: float32 already divided by its scale -> 4-bit codes (sign<<3 | magnitude index), round to nearest."""
    grid = E2M1.to(x.device)
    a = x.abs().clamp(max=6.0)
    idx = (a.unsqueeze(-1) - grid).abs().argmin(-1)
    sign = (x < 0) & (idx > 0)
    return (idx | (sign.to(idx.dtype) << 3)).to(torch.uint8), torch.where(x < 0, -grid[idx], grid[idx])


def quant_rows(w, gs):
    """w [R, 128] float32 -> (packed uint8 [R, 64], scales fp8 [R, 8], dequant float32 [R, 128])."""
    R, D = w.shape
    wb = w.reshape(R, D // 16, 16)
    amax = wb.abs().amax(-1, keepdim=True)
    best = None
    for m in MULTS:
        s = (amax / 6.0 * m / gs).to(torch.float8_e4m3fn)
        sf = s.float() * gs
        sf_safe = torch.where(sf > 0, sf, torch.ones_like(sf))
        codes, vals = encode_e2m1(wb / sf_safe)
        deq = vals * sf
        err = ((deq - wb) ** 2).sum(-1, keepdim=True)
        if best is None:
            best = [err, s, codes, deq]
        else:
            better = err < best[0]
            best[0] = torch.where(better, err, best[0])
            best[1] = torch.where(better, s.view(torch.uint8), best[1].view(torch.uint8)).view(torch.float8_e4m3fn)
            best[2] = torch.where(better, codes, best[2])
            best[3] = torch.where(better, deq, best[3])
    codes = best[2].reshape(R, D)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8)
    return packed, best[1].reshape(R, D // 16), best[3].reshape(R, D)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=262144)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    prefix = f"model.language_model.layers.{args.layer}.ple.ple_embedding.ngram_embedding"
    views = shard_views(args.model, prefix)
    dev = torch.device("cuda")
    t0 = time.time()
    # global scale from the table's absolute maximum
    amax = 0.0
    for v in views:
        for r0 in range(0, v.shape[0], args.chunk):
            t = torch.from_numpy(np.ascontiguousarray(v[r0:r0 + args.chunk])).view(torch.bfloat16).to(dev)
            amax = max(amax, t.float().abs().max().item())
    gs = amax / (6.0 * 448.0)
    print(f"table amax {amax:.6f}, global scale {gs:.3e} ({time.time() - t0:.0f}s)", flush=True)
    index = {}
    sse = ssq = 0.0
    for i, v in enumerate(views):
        packed_l, scale_l = [], []
        for r0 in range(0, v.shape[0], args.chunk):
            w = torch.from_numpy(np.ascontiguousarray(v[r0:r0 + args.chunk])).view(torch.bfloat16).to(dev).float()
            p, s, deq = quant_rows(w, gs)
            sse += ((deq - w) ** 2).sum().item()
            ssq += (w ** 2).sum().item()
            packed_l.append(p.cpu())
            scale_l.append(s.cpu())
        fn = f"ngram-nvfp4-{i:03d}.safetensors"
        tensors = {f"{prefix}.shard_{i}.weight": torch.cat(packed_l),
                   f"{prefix}.shard_{i}.weight_scale": torch.cat(scale_l)}
        if i == 0:
            tensors[f"{prefix}.weight_scale_2"] = torch.tensor(gs, dtype=torch.float32)
        save_file(tensors, os.path.join(args.out, fn), metadata={"format": "pt"})
        for k in tensors:
            index[k] = fn
        if i % 16 == 0:
            print(f"  shard {i}/{len(views)} rel_rmse so far {(sse / ssq) ** 0.5:.4f} ({time.time() - t0:.0f}s)",
                  flush=True)
    json.dump(index, open(os.path.join(args.out, "ngram_index.json"), "w"), indent=0)
    print(f"done: rel_rmse {(sse / ssq) ** 0.5:.5f}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
