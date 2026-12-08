#!/usr/bin/env python3
"""Vision checks (stdlib only): PNGs drawn here, sent as data URIs. (1) colour of a square, (2) number of shapes,
(3) the same with a large image (time to first token), (4) four images in one request. Exit code = failures."""
import argparse, base64, http.client, json, struct, sys, time, urllib.parse, zlib
import os as _os
OFF = _os.environ.get("BENCH_EFFORT_OFF", "off")  # vLLM qwen4 template: "off"; TensorFold: "none"


def png(w, h, shapes):
    """shapes: list of (x0, y0, x1, y1, (r, g, b)) rectangles on white."""
    rows = []
    for y in range(h):
        row = bytearray(b"\x00")
        line = bytearray(b"\xff\xff\xff" * w)
        for x0, y0, x1, y1, c in shapes:
            if y0 <= y < y1:
                line[3 * x0:3 * x1] = bytes(c) * (x1 - x0)
        rows.append(bytes(row + line))
    raw = zlib.compress(b"".join(rows), 6)

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", raw) + chunk(b"IEND", b"")


def uri(data):
    return "data:image/png;base64," + base64.b64encode(data).decode()


def ask(url, model, images, question, max_tokens=60):
    content = [{"type": "image_url", "image_url": {"url": uri(i)}} for i in images] + [{"type": "text", "text": question}]
    body = {"model": model, "max_tokens": max_tokens, "temperature": 0, "messages": [{"role": "user", "content": content}],
            "chat_template_kwargs": {"reasoning_effort": OFF}}
    u = urllib.parse.urlparse(url)
    c = http.client.HTTPConnection(u.hostname or "127.0.0.1", u.port or 80, timeout=600)
    t0 = time.time()
    c.request("POST", u.path, json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    data = json.loads(r.read())
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {str(data)[:300]}")
    return data["choices"][0]["message"]["content"] or "", time.time() - t0, data.get("usage", {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--many", type=int, default=20, help="images in the last check (1365x768 each, all different)")
    args = ap.parse_args()
    red = png(512, 512, [(156, 156, 356, 356, (220, 30, 30))])
    three = png(640, 480, [(60, 60, 180, 180, (30, 160, 60)), (260, 200, 380, 320, (30, 160, 60)),
                           (460, 60, 580, 180, (30, 160, 60))])
    big = png(1560, 1040, [(200, 200, 700, 700, (30, 60, 200)), (900, 300, 1400, 800, (240, 200, 20))])
    tests = [
        ("colour", [red], "What colour is the square? Answer with one word.", lambda a: "red" in a.lower()),
        ("count", [three], "How many green squares are in the image? Answer with a number.",
         lambda a: "3" in a or "three" in a.lower()),
        ("large 1560x1040", [big], "Name the two colours of the shapes, separated by a comma.",
         lambda a: "blue" in a.lower() and "yellow" in a.lower()),
        ("4 images", [red, three, big, red], "How many images did I send? Answer with a number.",
         lambda a: "4" in a or "four" in a.lower()),
    ]
    cols = {"red": (220, 30, 30), "green": (30, 160, 60), "blue": (30, 60, 200), "yellow": (240, 200, 20)}
    last = "blue"  # every image differs in position and colour; only the last one is asked for
    many = [png(1365, 768, [(20 + 23 * i, 100 + 7 * i, 180 + 23 * i, 260 + 7 * i, cols[last if i == args.many - 1 else ("red", "green", "yellow")[i % 3]])])
            for i in range(args.many)]
    tests.append((f"{args.many} images", many, "What colour is the square in the last image? Answer with one word.", lambda a: last in a.lower()))
    fails = 0
    for name, imgs, q, ok in tests:
        try:
            a, dt, u = ask(args.url, args.model, imgs, q)
            good = ok(a)
            print(f"[{'PASS' if good else 'FAIL'}] {name}: {a.strip()[:80]!r} ({dt:.2f} s, prompt {u.get('prompt_tokens')} tok)")
        except Exception as e:  # noqa: BLE001
            good = False
            print(f"[FAIL] {name}: {repr(e)[:200]}")
        fails += not good
    sys.exit(fails)


if __name__ == "__main__":
    main()
