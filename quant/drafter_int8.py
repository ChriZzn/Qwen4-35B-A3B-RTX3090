#!/usr/bin/env python3
"""INT8 (per output row, weight-only) version of the DFlash2 drafter for the sm86 kernel of patch 0003: MLP, o_proj and fc.
q/k/v stay bf16 (vLLM projects the context K/V from the raw weights), as do the small conv projections and the selector.

    python drafter_int8.py --src models/dflash2 --out models/dflash2-int8
"""
import argparse, json, os, re, shutil, sys

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gptq_convert import int8_channel, pack_int  # noqa: E402

PICK = re.compile(r"(^|\.)(mlp\.(gate_proj|up_proj|down_proj)|self_attn\.o_proj|fc)\.weight$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    out, n, worst = {}, 0, 0.0
    for k, w in load_file(os.path.join(a.src, "model.safetensors")).items():
        if not PICK.search(k):
            out[k] = w.contiguous()
            continue
        q, s = int8_channel(w.cuda())
        base = k[: -len(".weight")]
        out[base + ".weight_packed"] = pack_int(q, 8).cpu()
        out[base + ".weight_scale"] = s.cpu()
        out[base + ".weight_shape"] = torch.tensor(list(w.shape), dtype=torch.int64)
        worst = max(worst, ((q.float() * s.float()).cpu() - w.float()).norm().item() / w.float().norm().item())
        n += 1
    save_file(out, os.path.join(a.out, "model.safetensors"), metadata={"format": "pt"})
    cfg = json.load(open(os.path.join(a.src, "config.json")))
    cfg["quantization_config"] = {
        "quant_method": "compressed-tensors", "format": "pack-quantized", "quantization_status": "compressed",
        "config_groups": {"group_0": {
            # vLLM's drafter has the fused module names and no packed_modules_mapping: name both
            "targets": [r"re:.*mlp\.(gate_proj|up_proj|gate_up_proj|down_proj)$", r"re:.*self_attn\.o_proj$", r"re:(.*\.)?fc$"],
            "weights": {"num_bits": 8, "type": "int", "symmetric": True, "strategy": "channel", "group_size": None,
                        "dynamic": False, "actorder": None, "observer": "minmax"},
            "input_activations": None, "output_activations": None, "format": "pack-quantized"}},
        "ignore": [r"re:.*self_attn\.(q_proj|k_proj|v_proj|qkv_proj)$", r"re:.*kernel_projection$", r"re:.*hidden_projection$",
                   "lm_head", r"re:.*embed_tokens$"], "kv_cache_scheme": None}
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=2)
    for f in os.listdir(a.src):
        if f not in ("model.safetensors", "config.json") and os.path.isfile(os.path.join(a.src, f)):
            shutil.copy(os.path.join(a.src, f), a.out)
    size = sum(t.numel() * t.element_size() for t in out.values()) / 1e6
    print(f"{n} layers to INT8, worst relative error {worst:.4f}, {size:.0f} MB")


if __name__ == "__main__":
    main()
