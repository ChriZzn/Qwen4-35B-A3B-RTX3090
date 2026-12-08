"""Patch 0002's INT8 hyper-connection kernels against fp64 arithmetic on the same quantized weights, M = 1..300."""
import torch
from vllm.models.qwen4_exp.nvidia.ops import rtx_hc_sm86 as H
R, HC, D = 256, 4, 2048
bad = 0
for want in (True, False):
    n = R + (HC if want else 0)
    h = H.HCInt8(torch.randn(n, HC * D, device="cuda", dtype=torch.bfloat16) * 0.02, torch.randn(HC * D, R, device="cuda", dtype=torch.bfloat16) * 0.05, R, HC, n, want)
    wd = (h.qd.double().view(n, -1, H.GS) * h.sd.double()[:, :, None]).view(n, -1); wu = h.qu.double() * h.su.double()[:, None]
    for M in (1, 2, 3, 5, 12, 15, 16, 17, 32, 48, 64, 65, 200, 300):
        x = torch.randn(M, HC * D, device="cuda", dtype=torch.bfloat16)
        y = x.double() @ wd.T; a = y[:, :R] / HC; ra = a * torch.sigmoid(a)
        e = [0.0, 0.0, 0.0]
        for _ in range(3):  # repeated: the split-K tickets must reset
            act, inj = h.down(x)
            g = torch.sigmoid(act.double() @ wu.T) * x.double(); ro = g.view(M, HC, D).sum(1) / HC
            out = h.up_mix(act, x)
            e[0] = max(e[0], ((act.double() - ra).abs().max() / ra.abs().max()).item()); e[2] = max(e[2], ((out.double() - ro).abs().max() / ro.abs().max()).item())
            if want:
                e[1] = max(e[1], ((inj.double() - y[:, R:]).abs().max() / y[:, R:].abs().max()).item())
        ok = max(e) < 8e-3; bad += not ok
        print(f"inject={want} M={M:3d}: rel err down {e[0]:.1e} inject {e[1]:.1e} up_mix {e[2]:.1e} {'ok' if ok else 'BAD'}")
print("ALL OK" if not bad else f"{bad} BAD")
