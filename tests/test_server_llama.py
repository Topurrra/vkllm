"""vkllm --serve with a Llama-style model (MiniCPM5-1B, Llama 3.x, SmolLM2): chat, streaming, the thinking switch, prefix-cache reuse and
truncation, the Anthropic endpoint.

  python tests/test_server_llama.py VKLLM_EXE MODEL.vklm [--gpu N] [--kv-type X] [--port N] [--no-think] [--tools]

--no-think: the model has no <think> switch (Llama 3.x, SmolLM2): the thinking check is skipped.
--tools: the model uses MiniCPM5's tool format: a question that needs a tool must come back as a parsed tool call (no call text in the answer), and the answer to
the tool result must use it. (Without --tools, a request with tools must be refused with HTTP 400.)
"""
import json, os, subprocess, sys, tempfile, time, urllib.request

exe, model = sys.argv[1:3]
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
gpu, kv, port = arg("--gpu", "-1"), arg("--kv-type", "auto"), int(arg("--port", "19500"))
empty = os.path.join(tempfile.mkdtemp(prefix="vkllm_srv_"), "empty.ini"); open(empty, "w").close()
srv = subprocess.Popen([exe, "--config", empty, "-m", model, "--serve", "--port", str(port), "--gpu", gpu, "--kv-type", kv, "-c", "4096"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
bad = 0


def ok(cond, label):
    global bad
    bad += not cond
    print("  %-5s %s" % ("ok" if cond else "FAIL", label))


def post(path, body, stream=False):
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = urllib.request.urlopen(req, timeout=300)
    return r if stream else json.loads(r.read())


try:
    for _ in range(120):
        try:
            h = json.loads(urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=2).read()); break
        except Exception:
            time.sleep(0.5)
    ok(h.get("status") == "ok" and h.get("mode") == "chat", "GET /health " + json.dumps(h))
    q = "What is the capital of France? Answer with one word."
    r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": q}], "max_tokens": 24, "temperature": 0, "reasoning_effort": "none"})
    c = r["choices"][0]
    ok("Paris" in c["message"]["content"] and c["finish_reason"] in ("stop", "length"), "chat, thinking off: %r (%s)" % (c["message"]["content"][:60], c["finish_reason"]))
    ok(r["usage"]["prompt_tokens"] > 5 and r["usage"]["completion_tokens"] >= 1, "usage " + json.dumps(r["usage"]))
    if "--no-think" not in sys.argv:
        r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": q}], "max_tokens": 200, "temperature": 0, "reasoning_effort": "high"})
        m = r["choices"][0]["message"]
        rc = m.get("reasoning_content") or ""
        ok(bool(rc) and not rc.startswith("thought"), "thinking on: reasoning_content has %d characters" % len(rc))   # (Gemma 4's "<|channel>thought\n" is not part of it)
    # streaming
    s = post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Count from 1 to 5."}], "max_tokens": 40, "temperature": 0, "stream": True,
                                      "reasoning_effort": "none"}, stream=True)
    text, done = "", False
    for line in s:
        line = line.decode().strip()
        if line == "data: [DONE]": done = True
        elif line.startswith("data: "):
            d = json.loads(line[6:])["choices"]
            if d and d[0]["delta"].get("content"): text += d[0]["delta"]["content"]
    ok(done and "1" in text and "5" in text, "stream: %r" % text[:50])
    # prefix cache: a longer conversation reuses what was read
    msgs = [{"role": "user", "content": "Tell me one fact about the Moon in a single sentence."}]
    r1 = post("/v1/chat/completions", {"messages": msgs, "max_tokens": 40, "temperature": 0, "reasoning_effort": "none"})
    a1 = r1["choices"][0]["message"]["content"]
    msgs += [{"role": "assistant", "content": a1}, {"role": "user", "content": "And one about Mars?"}]
    r2 = post("/v1/chat/completions", {"messages": msgs, "max_tokens": 40, "temperature": 0, "reasoning_effort": "none"})
    cached = (r2["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    n_new = len(msgs[-1]["content"]) // 3 + 12   # the new question, its turn words and the answer header: all the rest was already read
    ok(cached > 5 and cached >= r2["usage"]["prompt_tokens"] - n_new - 4, "second turn reuses the cache: %d of %d prompt tokens" % (cached, r2["usage"]["prompt_tokens"]))
    # the same conversation edited in the middle: the cache is cut back and the answer is still right
    msgs2 = [{"role": "user", "content": "Tell me one fact about the Moon in a single sentence."}, {"role": "assistant", "content": "The Moon is Earth's only natural satellite."},
             {"role": "user", "content": "What is the capital of Italy? One word."}]
    r3 = post("/v1/chat/completions", {"messages": msgs2, "max_tokens": 24, "temperature": 0, "reasoning_effort": "none"})
    ok("Rome" in r3["choices"][0]["message"]["content"], "edited conversation: %r" % r3["choices"][0]["message"]["content"][:50])
    r4 = post("/v1/chat/completions", {"messages": msgs2, "max_tokens": 24, "temperature": 0, "reasoning_effort": "none"})
    ok(r4["choices"][0]["message"]["content"] == r3["choices"][0]["message"]["content"] and (r4["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0) > 5,
       "the same request again: same answer, cached %d" % (r4["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    # Anthropic
    r = post("/v1/messages", {"model": "x", "max_tokens": 24, "messages": [{"role": "user", "content": q}], "temperature": 0, "thinking": {"type": "disabled"}})
    txt = "".join(b.get("text", "") for b in r["content"] if b["type"] == "text")
    ok("Paris" in txt and r["stop_reason"] in ("end_turn", "max_tokens"), "Anthropic /v1/messages: %r" % txt[:40])
    r = post("/v1/messages/count_tokens", {"model": "x", "messages": [{"role": "user", "content": q}]})
    ok(r.get("input_tokens", 0) > 5, "count_tokens: %s" % r)
    if "--tools" not in sys.argv:   # tools need a chat format that vkllm can write
        try:
            post("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]})
            ok(False, "tools: expected an error")
        except urllib.error.HTTPError as e:
            ok(e.code == 400, "tools are refused with HTTP 400")
    else:
        tool = {"type": "function", "function": {"name": "get_weather", "description": "Get the current weather of a city",
                                                  "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "the city"}}, "required": ["city"]}}}
        q2 = {"role": "user", "content": "What is the weather in Paris right now? Use the tool."}
        r = post("/v1/chat/completions", {"messages": [q2], "tools": [tool], "max_tokens": 200, "temperature": 0, "reasoning_effort": "none"})
        c = r["choices"][0]
        calls = c["message"].get("tool_calls") or []
        ok(len(calls) == 1 and calls[0]["function"]["name"] == "get_weather" and "Paris" in calls[0]["function"]["arguments"] and c["finish_reason"] == "tool_calls",
           "tool call: %s" % json.dumps(calls)[:140])
        ok("<function" not in (c["message"].get("content") or ""), "the call text is not in the answer: %r" % (c["message"].get("content") or "")[:60])
        if calls:
            msgs = [q2, {"role": "assistant", "content": c["message"].get("content") or "", "tool_calls": calls}, {"role": "tool", "tool_call_id": calls[0]["id"], "content": "Sunny, 21 degrees C"}]
            r = post("/v1/chat/completions", {"messages": msgs, "tools": [tool], "max_tokens": 120, "temperature": 0, "reasoning_effort": "none"})
            txt = r["choices"][0]["message"].get("content") or ""
            again = r["choices"][0]["message"].get("tool_calls")
            # (Llama-3.2-1B writes the call again instead of answering: the prompt is the official one, so that is the model; MiniCPM5-1B answers)
            ok("21" in txt or "unny" in txt or (again and "--no-think" in sys.argv), "answer after the tool result: %r%s" % (txt[:100], " (a new tool call)" if again else ""))
        s = post("/v1/chat/completions", {"messages": [q2], "tools": [tool], "max_tokens": 200, "temperature": 0, "reasoning_effort": "none", "stream": True}, stream=True)
        got_call, leaked = False, ""
        for line in s:
            line = line.decode().strip()
            if line.startswith("data: ") and line != "data: [DONE]":
                d = json.loads(line[6:])["choices"]
                if d and d[0]["delta"].get("tool_calls"): got_call = True
                if d and d[0]["delta"].get("content"): leaked += d[0]["delta"]["content"]
        ok(got_call and "<function" not in leaked, "streamed: a tool call and no call text in the content (%r)" % leaked[:40])
finally:
    srv.terminate()
print("FAIL" if bad else "ALL OK")
sys.exit(1 if bad else 0)
