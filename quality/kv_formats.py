"""KV cache formats as exact torch functions: simulation for the quality test and oracle for the kernels. Last dim = one head vector (256)."""
import torch

LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)  # E2M1


def nvfp4_encode(x):
    """vLLM's _store_qat_row: one E4M3 scale per 16 values, E2M1 codes, ties to even. -> (codes uint8 [.., 256], scale bytes uint8 [.., 16])"""
    g = x.float().unflatten(-1, (-1, 16)); a = g.abs(); amax = torch.where(a == a, a, torch.inf).amax(-1)
    scale = (amax * (1.0 / 6.0)).clamp(2.0 ** -9, 448.0).to(torch.float8_e4m3fn)
    sb = torch.where(amax < torch.inf, scale.view(torch.uint8), torch.tensor(0x7F, dtype=torch.uint8, device=x.device)); s = scale.float()[..., None]
    c = (a > 0.25 * s).int() + (a >= 0.75 * s).int() + (a > 1.25 * s).int() + (a >= 1.75 * s).int() + (a > 2.5 * s).int() + (a >= 3.5 * s).int() + (a > 5.0 * s).int()
    return (c | (torch.signbit(g).int() << 3)).to(torch.uint8).flatten(-2), sb


def nvfp4_decode(codes, sb):
    v = torch.tensor(LEVELS, device=codes.device)[(codes & 7).long()] * torch.where(codes >= 8, -1.0, 1.0)
    return (v.unflatten(-1, (-1, 16)) * sb.view(torch.float8_e4m3fn).float()[..., None]).flatten(-2)


def rotation(d, device):
    h = torch.ones(1, 1, device=device)
    while h.shape[0] < d:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    signs = torch.randint(0, 2, (d,), generator=torch.Generator().manual_seed(3090)).to(device) * 2.0 - 1
    return h * signs / d ** 0.5  # x @ R.T rotates, y @ R rotates back


def uniform(y, bits, step):
    s = y.square().mean(-1, keepdim=True).sqrt().bfloat16().float() * step; n = 1 << (bits - 1)  # one BF16 scale per vector
    return (torch.floor(y / s.clamp(min=1e-30)).clamp(-n, n - 1) + 0.5) * s


LUT4_BYTES = [7, 13, 16, 18, 20, 21, 22, 24]  # fp16 high bytes of the 8 magnitudes; their low byte is LUT4_BYTES[0]
LUT4_STEP = 1364.4185969907203  # factor between the table values and the RMS of the vector


def lut4(y, search=False):
    """4 bits with levels placed for a Gaussian, one BF16 scale (RMS) per vector. search: best of five scales per vector."""
    lv = torch.tensor([(t << 8) | LUT4_BYTES[0] for t in LUT4_BYTES], dtype=torch.int16, device=y.device).view(torch.float16).float() * LUT4_STEP
    mid = (lv[1:] + lv[:-1]) / 2; rms = y.square().mean(-1, keepdim=True).sqrt(); best = None
    for f in ((1.0, 0.92, 0.96, 1.04, 1.08) if search else (1.0,)):
        s = (rms * f).bfloat16().float(); q = lv[torch.bucketize((y.abs() / s.clamp(min=1e-30)).contiguous(), mid)] * torch.where(y < 0, -1.0, 1.0) * s; e = (q - y).square().sum(-1, keepdim=True)
        best = (q, e) if best is None else (torch.where(e < best[1], q, best[0]), torch.minimum(e, best[1]))
    return best[0]


MIXED = {"k5v4": ("rot5", "rot4"), "k4v5": ("rot4", "rot5"), "k6v4": ("rot6", "rot4")}  # (keys, values)


def simulate(name, x, role="k"):
    """What attention sees of x (BF16; role q, k or v) when the cache has this format."""
    is_q = role == "q"
    if name in MIXED and not is_q:
        name = MIXED[name][role == "v"]
    if name == "bf16" or (is_q and name != "fp8"):
        return x
    if name == "fp8":  # today's cache; its query is FP8 as well
        return x.float().clamp(-448, 448).to(torch.float8_e4m3fn).to(x.dtype)
    if name == "nvfp4":
        return nvfp4_decode(*nvfp4_encode(x)).to(x.dtype)
    R = rotation(x.shape[-1], x.device); y = x.float() @ R.T
    y = {"rot_nvfp4": lambda: nvfp4_decode(*nvfp4_encode(y)), "rot4": lambda: uniform(y, 4, 0.335), "rot3": lambda: uniform(y, 3, 0.586),
         "rot5": lambda: uniform(y, 5, 0.188), "rot6": lambda: uniform(y, 6, 0.104), "lut4": lambda: lut4(y), "lut4s": lambda: lut4(y, True)}[name]()
    return (y @ R).to(x.dtype)


BITS = {"bf16": 16, "fp8": 8, "nvfp4": 4.5, "rot_nvfp4": 4.5, "rot4": 4.0625, "rot3": 3.0625, "rot5": 5.0625, "k5v4": 4.5625, "k4v5": 4.5625, "k6v4": 5.0625, "lut4": 4.0625, "lut4s": 4.0625}
