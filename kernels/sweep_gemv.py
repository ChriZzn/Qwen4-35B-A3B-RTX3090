"""Best launch settings of the split-K INT8/BF16 GEMV (patch 0003) per layer shape, M=5 (4 drafts + 1) and M=1.
30 distinct weight copies in one captured CUDA graph, like the model's layers: nothing stays in L2, no Python overhead."""
import itertools, time, torch
from vllm.model_executor.kernels.linear.mixed_precision import rtx_w8a16 as R
from vllm.triton_utils import triton

SHAPES = [("in_proj qkv+z", 12288, 2048, True), ("out_proj / o_proj", 2048, 4096, True), ("shared down", 2048, 512, True),
          ("shared gate+up", 1024, 2048, True), ("router", 256, 2048, False), ("in_proj_ba", 64, 2048, False)]
ws = torch.empty(16 * 32 * 16384, device="cuda"); tk = torch.zeros(8192, dtype=torch.int32, device="cuda")


def bench(N, K, int8, M, bn, split, bk, stages, warps):
    reps = 30
    w = [torch.randint(-127, 128, (N, K), dtype=torch.int8, device="cuda") if int8 else
         torch.randn(N, K, dtype=torch.bfloat16, device="cuda") for _ in range(reps)]
    s = torch.rand(N, device="cuda"); x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
    y = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")

    def go():
        for a in w:
            R._gemv_splitk_kernel[(triton.cdiv(N, bn), split)](x, a, s if int8 else x, ws, tk, y, M, N, K, K, N, K_PER=K // split,
                SPLIT=split, BLOCK_M=16, BLOCK_N=bn, BLOCK_K=bk, HAS_SCALE=int8, num_warps=warps, num_stages=stages)
    go(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        go()
    g.replay(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(40):
        g.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / 40 / reps * 1e6


for name, N, K, int8 in SHAPES:
    mb = N * K * (1 if int8 else 2) / 1e6
    bm, bn0, sp0 = R._gemv_config(N, K, 5)
    cur = bench(N, K, int8, 5, bn0, sp0, 128 if (K // sp0) % 128 == 0 else 64, 3, 4)
    res = []
    for bn, sp, bk, st, wp in itertools.product((16, 32, 64), (1, 2, 4, 8, 16), (64, 128, 256), (2, 3, 4), (2, 4)):
        if K % sp or (K // sp) % bk or K // sp < bk or N % bn or 16 * sp * N > ws.numel() or N // bn * sp < 4:
            continue
        try:
            res.append((bench(N, K, int8, 5, bn, sp, bk, st, wp), bn, sp, bk, st, wp))
        except Exception as e:  # noqa: BLE001
            print("skip", bn, sp, bk, st, wp, str(e)[:60])
    res.sort()
    print(f"{name} N={N} K={K} {mb:.2f} MB | now bn={bn0} split={sp0}: {cur:.2f} us ({mb / cur * 1e3:.0f} GB/s)", flush=True)
    for r in res[:3]:
        print(f"   {r[0]:.2f} us ({mb / r[0] * 1e3:.0f} GB/s) block_n={r[1]} split={r[2]} block_k={r[3]} stages={r[4]} warps={r[5]}", flush=True)
