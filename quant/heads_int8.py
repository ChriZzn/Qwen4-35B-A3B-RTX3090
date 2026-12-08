#!/usr/bin/env python3
"""Quantize lm_head and embed_tokens of a converted checkpoint to INT8 per output row (compressed-tensors WNA16,
8-bit, channel), in place: writes model-heads-int8.safetensors, updates the index and the quantization config.
Needs the vLLM patch 0001-quant-heads-mtp-share (quant_config on VocabParallelEmbedding / ParallelLMHead).

    python heads_int8.py --ckpt models/q4-rtn-g128 [--embed] [--lm-head]
"""
import argparse, json, os, sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gptq_convert import int8_channel, pack_int  # noqa: E402

NAMES = {"lm_head": "lm_head.weight", "embed": "model.language_model.embed_tokens.weight"}
TARGETS = {"lm_head": "re:.*lm_head$", "embed": "re:.*embed_tokens$"}
IGNORES = {"lm_head": "lm_head", "embed": "re:.*embed_tokens.*"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--lm-head", action="store_true")
    ap.add_argument("--embed", action="store_true")
    args = ap.parse_args()
    which = [k for k in ("lm_head", "embed") if getattr(args, k.replace("-", "_"))]
    ip = os.path.join(args.ckpt, "model.safetensors.index.json")
    idx = json.load(open(ip))
    wm = idx["weight_map"]
    out = {}
    for k in which:
        name = NAMES[k]
        if name not in wm:
            print(f"{name} not in checkpoint (already quantized?)")
            continue
        with safe_open(os.path.join(args.ckpt, wm[name]), framework="pt") as f:
            w = f.get_tensor(name)
        q, s = int8_channel(w.cuda())
        base = name[: -len(".weight")]
        out[base + ".weight_packed"] = pack_int(q, 8).cpu()
        out[base + ".weight_scale"] = s.cpu()
        out[base + ".weight_shape"] = torch.tensor(list(w.shape), dtype=torch.int64)
        deq = (q.float() * s.float()).cpu()
        print(f"{name}: {tuple(w.shape)} rel_rmse {((deq - w.float()).norm() / w.float().norm()).item():.5f}")
        del wm[name]  # the BF16 copy stays in its shard file but is no longer indexed
    # vLLM's loader reads every tensor of every shard file, indexed or not: drop the BF16 copies physically
    from safetensors.torch import load_file
    for f in sorted({fn for fn in set(json.load(open(ip))["weight_map"].values())}):
        path = os.path.join(args.ckpt, f)
        with safe_open(path, framework="pt") as h:
            keys = list(h.keys())
        stale = [k for k in keys if k in [NAMES[w] for w in which]]
        if stale:
            t = load_file(path)
            for k in stale:
                del t[k]
            save_file(t, path + ".tmp", metadata={"format": "pt"})
            os.replace(path + ".tmp", path)
            print(f"removed {stale} from {f}")
    fn = "model-heads-int8.safetensors"
    save_file(out, os.path.join(args.ckpt, fn), metadata={"format": "pt"})
    for k in out:
        wm[k] = fn
    json.dump(idx, open(ip, "w"), indent=1)
    cp = os.path.join(args.ckpt, "config.json")
    cfg = json.load(open(cp))
    qc = cfg["quantization_config"]
    g1 = qc["config_groups"].setdefault("group_1", {
        "targets": [], "weights": {"num_bits": 8, "type": "int", "symmetric": True, "strategy": "channel",
                                   "group_size": None, "dynamic": False, "actorder": None, "observer": "minmax"},
        "input_activations": None, "output_activations": None, "format": "pack-quantized"})
    for k in which:
        if TARGETS[k] not in g1["targets"]:
            g1["targets"].append(TARGETS[k])
        qc["ignore"] = [x for x in qc["ignore"] if x != IGNORES[k]]
    json.dump(cfg, open(cp, "w"), indent=2)
    print("updated", args.ckpt)


if __name__ == "__main__":
    main()
