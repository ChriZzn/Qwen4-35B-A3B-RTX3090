"""Patch 0003's linear kernels against fp32 for every dense shape of the model and drafter, M = 1..64."""
import torch
from vllm.model_executor.kernels.linear.mixed_precision import rtx_w8a16 as R
bad = 0
for N, K, int8 in [(12288, 2048, 1), (8192, 2048, 1), (2048, 4096, 1), (2048, 512, 1), (1024, 2048, 1), (512, 2048, 1), (2048, 2048, 1),
                   (2048, 6144, 1), (2048, 10240, 1), (1024, 2048, 0), (256, 2048, 0), (64, 2048, 0), (1, 2048, 0)]:
    w = torch.randint(-127, 128, (N, K), dtype=torch.int8, device="cuda") if int8 else torch.randn(N, K, dtype=torch.bfloat16, device="cuda")
    s = torch.rand(N, device="cuda") * 1e-2 + 1e-3
    worst = 0.0
    for M in (1, 3, 5, 12, 16, 17, 32) + ((48, 64) if int8 else ()):
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
        r = x.double() @ w.double().T * (s.double() if int8 else 1)
        for _ in range(3):  # repeated: the split-K tickets must reset
            y = R.w8a16_linear(x, w, s) if int8 else R.small_linear(x, w)
            worst = max(worst, ((y.double() - r).abs().max() / r.abs().max()).item())
    bad += worst > 6e-3
    print(f"N={N:5d} K={K:5d} {'int8' if int8 else 'bf16'}: worst rel err {worst:.1e} {'BAD' if worst > 6e-3 else 'ok'}")
print("ALL OK" if not bad else f"{bad} BAD")
