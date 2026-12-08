#!/usr/bin/env python3
"""Functional checks of the served API (stdlib only): alias, reasoning on/off, tool call, strict JSON schema,
streaming usage, a multi-turn follow-up. Exit code = number of failed checks.

    python api_checks.py [--url http://127.0.0.1:8000/v1]
"""
import argparse, http.client, json, sys, urllib.parse
import os as _os
OFF = _os.environ.get("BENCH_EFFORT_OFF", "off")  # vLLM qwen4 template: "off"; TensorFold: "none"


def post(url, body, stream=False):
    u = urllib.parse.urlparse(url)
    c = http.client.HTTPConnection(u.hostname or "127.0.0.1", u.port or 80, timeout=600)
    c.request("POST", u.path, json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    data = r.read()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {data[:300]!r}")
    return data if stream else json.loads(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
    args = ap.parse_args()
    chat = args.url.rstrip("/") + "/chat/completions"
    off = {"chat_template_kwargs": {"reasoning_effort": OFF}}
    fails = 0

    def check(name, fn):
        nonlocal fails
        try:
            ok, info = fn()
        except Exception as e:  # noqa: BLE001
            ok, info = False, repr(e)[:300]
        fails += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {info}")

    def names():  # exactly one served name, and it answers
        import urllib.request
        ids = [m["id"] for m in json.load(urllib.request.urlopen(args.url.rstrip("/") + "/models", timeout=30))["data"]]
        r = post(chat, {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Say OK."}], "max_tokens": 8, **off})
        return ids == ["qwen4-35b-a3b"], f"{ids} {r['choices'][0]['message']['content']}"

    def reasoning_on():
        r = post(chat, {"model": "qwen4-35b-a3b", "max_tokens": 600, "temperature": 0,
                        "chat_template_kwargs": {"reasoning_effort": "low"},
                        "messages": [{"role": "user", "content": "What is 17*23? Answer with the number."}]})
        m = r["choices"][0]["message"]
        rc = m.get("reasoning_content") or m.get("reasoning") or ""
        return ("391" in (m.get("content") or "")), f"reasoning {len(rc)} chars, answer {m.get('content')!r}"

    def tool_call():
        tools = [{"type": "function", "function": {
            "name": "get_weather", "description": "Current weather for a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                                                            "unit": {"type": "string", "enum": ["c", "f"]}},
                           "required": ["city"]}}}]
        r = post(chat, {"model": "qwen4-35b-a3b", "max_tokens": 200, "temperature": 0, "tools": tools, "tool_choice": "auto",
                        "messages": [{"role": "user", "content": "What's the weather in Vienna in celsius?"}], **off})
        tc = r["choices"][0]["message"].get("tool_calls") or []
        ok = bool(tc) and tc[0]["function"]["name"] == "get_weather" and \
            json.loads(tc[0]["function"]["arguments"]).get("city", "").lower().startswith("vienna")
        return ok, json.dumps(tc)[:200]

    def json_schema():
        schema = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"},
                                                   "tags": {"type": "array", "items": {"type": "string"},
                                                            "maxItems": 5}},
                  "required": ["name", "age", "tags"], "additionalProperties": False}
        r = post(chat, {"model": "qwen4-35b-a3b", "max_tokens": 600, "temperature": 0,
                        "response_format": {"type": "json_schema",
                                            "json_schema": {"name": "person", "schema": schema, "strict": True}},
                        "messages": [{"role": "user", "content": "Invent a person."}], **off})
        ch = r["choices"][0]
        obj = json.loads(ch["message"]["content"])
        ok = set(obj) == {"name", "age", "tags"} and isinstance(obj["age"], int) and len(obj["tags"]) <= 5
        return ok, f"finish={ch.get('finish_reason')} " + json.dumps(obj)[:200]

    def streaming_usage():
        data = post(chat, {"model": "qwen4-35b-a3b", "max_tokens": 32, "stream": True, "stream_options": {"include_usage": True},
                           "messages": [{"role": "user", "content": "Count to five."}], **off}, stream=True)
        lines = [l for l in data.decode().splitlines() if l.startswith("data: ") and l != "data: [DONE]"]
        usage = [json.loads(l[6:]).get("usage") for l in lines if json.loads(l[6:]).get("usage")]
        return bool(usage), f"{len(lines)} chunks, usage {usage[-1] if usage else None}"

    def multi_turn():
        msgs = [{"role": "user", "content": "My name is Ada. Remember it."}]
        r1 = post(chat, {"model": "qwen4-35b-a3b", "max_tokens": 40, "temperature": 0, "messages": msgs, **off})
        msgs += [{"role": "assistant", "content": r1["choices"][0]["message"]["content"]},
                 {"role": "user", "content": "What is my name?"}]
        r2 = post(chat, {"model": "qwen4-35b-a3b", "max_tokens": 20, "temperature": 0, "messages": msgs, **off})
        a = r2["choices"][0]["message"]["content"]
        return "Ada" in a, a

    for n, f in [("served name", names), ("reasoning low", reasoning_on), ("tool call", tool_call),
                 ("strict json_schema", json_schema), ("streaming usage", streaming_usage),
                 ("multi-turn", multi_turn)]:
        check(n, f)
    sys.exit(fails)


if __name__ == "__main__":
    main()
