#!/usr/bin/env python3
"""Started by serve.sh next to the server: once /health answers, send two image requests (small and large) so the
vision path's kernels are compiled before the first user image (4-7 s otherwise). Stdlib only."""
import base64, http.client, json, struct, sys, time, zlib

MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen4-35b-a3b"


def png(w, h):
    row = b"\x00" + bytes([200, 60, 30]) * w
    raw = zlib.compress(row * h, 6)

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", raw) + chunk(b"IEND", b"")


def call(method, path, body=None):
    c = http.client.HTTPConnection("127.0.0.1", 8000, timeout=300)
    c.request(method, path, json.dumps(body) if body else None, {"Content-Type": "application/json"})
    r = c.getresponse()
    r.read()
    return r.status


for _ in range(720):
    try:
        if call("GET", "/health") == 200:
            break
    except OSError:
        pass
    time.sleep(5)
else:
    sys.exit(0)
for w, h in [(512, 512), (1560, 1040)]:
    uri = "data:image/png;base64," + base64.b64encode(png(w, h)).decode()
    t = time.time()
    try:
        st = call("POST", "/v1/chat/completions", {
            "model": MODEL, "max_tokens": 1, "temperature": 0,
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}},
                                                      {"type": "text", "text": "Colour?"}]}]})
        print(f"[warmup] image {w}x{h}: HTTP {st} in {time.time() - t:.1f} s", flush=True)
    except OSError as e:
        print(f"[warmup] image {w}x{h} failed: {e}", flush=True)
