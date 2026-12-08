#!/usr/bin/env python3
"""Top-K log-probs of an EXL3 model (ExLlamaV3, cache-free full-sequence forward) on the reference's sequences,
saved in the ref_logits.py format, so compare_ref.py compares it with the BF16 reference exactly like our own quants.

    python score_exl3.py -m MODEL_DIR -ngr --ref ref_bf16_det.pt --out ref_exl3.pt
"""
import argparse, time

import torch
from exllamav3 import model_init



@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    model_init.add_args(ap, cache=False)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--topk", type=int, default=1000)
    args = ap.parse_args()
    model, config, _, tokenizer = model_init.init(args, override_dynamic_seq_len=2048, max_output_size=2048,
                                                  max_output_factor=1)
    bpw_layer, bpw_head, _ = model.get_storage_info()
    print(f"model {args.model_dir}: {bpw_layer:.2f} bpw layers / {bpw_head:.2f} bpw head", flush=True)
    ref = torch.load(args.ref)
    results, t0, n_tok = [], time.time(), 0
    for si, s in enumerate(ref["seqs"]):
        ids = s["ids"].long()
        logits = model.forward(ids.unsqueeze(0), {"attn_mode": "flash_attn_nc"})[0]
        vocab = getattr(config, "unpadded_vocab_size", None) or logits.shape[-1]
        lp = torch.log_softmax(logits[: ids.shape[0] - 1, :vocab].float(), dim=-1)
        tgt = ids[1:].to(lp.device)
        nll = -lp.gather(1, tgt.unsqueeze(1)).squeeze(1).cpu()
        v, i = lp.topk(args.topk, dim=-1)
        results.append({"ids": s["ids"], "nll": nll, "top_ids": i.int().cpu(), "top_lp": v.half().cpu()})
        n_tok += ids.shape[0]
        print(f"seq {si + 1}/{len(ref['seqs'])} ({n_tok / (time.time() - t0):.0f} tok/s)", flush=True)
    torch.save({"model": args.model_dir, "topk": args.topk, "seqs": results}, args.out)
    nll = torch.cat([r["nll"] for r in results])
    print(f"done: {nll.numel()} targets, mean NLL {nll.mean():.4f}, PPL {nll.mean().exp():.3f}")


if __name__ == "__main__":
    main()
