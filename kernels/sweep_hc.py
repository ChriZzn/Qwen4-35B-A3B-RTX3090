"""Best launch settings of the INT8 hyper-connection kernels (patch 0002) at M=5 and M=12: 40 weight copies in one CUDA graph."""
import itertools, time, torch
from vllm.models.qwen4_exp.nvidia.ops import rtx_hc_sm86 as H
from vllm.triton_utils import triton

R, HC, D, REPS = 256, 4, 2048, 40
ND = R + HC
qd = [torch.randint(-127, 128, (ND, HC * D), dtype=torch.int8, device="cuda") for _ in range(REPS)]
sd = torch.rand(ND, HC * D // H.GS, device="cuda") * 1e-3
qu = [torch.randint(-127, 128, (HC * D, R), dtype=torch.int8, device="cuda") for _ in range(REPS)]
su = torch.rand(HC * D, device="cuda") * 1e-3
ws = torch.empty(4096 * ND, device="cuda"); tk = torch.zeros(1024, dtype=torch.int32, device="cuda")


def timed(go):
    go(); torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        go()
    g.replay(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(40):
        g.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / 40 / REPS * 1e6


for M in (5, 12):
    xn = torch.randn(M, HC * D, dtype=torch.bfloat16, device="cuda")
    act = torch.empty(M, R, dtype=torch.bfloat16, device="cuda"); inj = torch.empty(M, HC, dtype=torch.bfloat16, device="cuda")
    out = torch.empty(M, D, dtype=torch.bfloat16, device="cuda")

    def down(split, bn, bk, st, wp):
        nt = triton.cdiv(ND, bn)
        def go():
            for q in qd:
                H._hc_down_kernel[(nt, split, 1)](xn, q, sd, ws, tk, act, inj, M, ND, HC * D, HC * D, 16, nt, K_PER=HC * D // split,
                    SPLIT=split, BLOCK_M=16, BLOCK_N=bn, BLOCK_K=bk, GSZ=H.GS, R=R, HC=HC, WANT_INJ=True, num_warps=wp, num_stages=st)
        return timed(go)

    def up(bd, st, wp):
        def go():
            for q in qu:
                H._hc_up_mix_kernel[(D // bd, 1)](act, q, su, xn, out, M, D, HC * D, R=R, HC=HC, BLOCK_M=16, BLOCK_D=bd, num_warps=wp, num_stages=st)
        return timed(go)

    for name, fn, cur, grid in [("down", down, (16, 32, 128, 2, 4), itertools.product((8, 16, 32), (16, 32, 64), (64, 128), (2, 3, 4), (2, 4))),
                                ("up_mix", up, (16, 2, 4), itertools.product((8, 16, 32, 64), (1, 2, 3), (1, 2, 4, 8)))]:
        res = []
        for c in grid:
            try:
                res.append((fn(*c), c))
            except Exception as e:  # noqa: BLE001
                print("skip", name, c, str(e)[:50])
        res.sort(); now = fn(*cur)
        print(f"M={M} {name}: now {cur} {now:.2f} us", flush=True)
        for t, c in res[:4]:
            print(f"   {t:.2f} us {c}", flush=True)
