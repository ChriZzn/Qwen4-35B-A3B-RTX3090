#!/usr/bin/env python3
"""Add the NVFP4 n-gram table (ngram_nvfp4.py output) to a converted checkpoint: hard-link the table files, merge
their entries into model.safetensors.index.json, set text_config.ple_embedding_dtype = "nvfp4".

    python merge_ngram.py --ckpt models/q4-w4g128 --ngram models/ngram-nvfp4
"""
import argparse, json, os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ngram", required=True)
    args = ap.parse_args()
    nidx = json.load(open(os.path.join(args.ngram, "ngram_index.json")))
    for fn in sorted(set(nidx.values())):
        dst = os.path.join(args.ckpt, fn)
        if not os.path.exists(dst):
            os.link(os.path.join(args.ngram, fn), dst)
    ip = os.path.join(args.ckpt, "model.safetensors.index.json")
    idx = json.load(open(ip))
    idx["weight_map"] = {k: v for k, v in idx["weight_map"].items() if ".ngram_embedding.shard_" not in k}
    idx["weight_map"].update(nidx)
    json.dump(idx, open(ip, "w"), indent=1)
    cp = os.path.join(args.ckpt, "config.json")
    cfg = json.load(open(cp))
    cfg.setdefault("text_config", cfg)["ple_embedding_dtype"] = "nvfp4"
    json.dump(cfg, open(cp, "w"), indent=2)
    print(f"merged {len(nidx)} n-gram tensors into {args.ckpt}")


if __name__ == "__main__":
    main()
