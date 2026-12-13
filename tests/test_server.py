"""End-to-end test of vkllm --serve (OpenAI, Anthropic and JEV endpoints, multi-turn prefix cache) with nothing but urllib.

  python tests/test_server.py bin\vkllm.exe qwen3.5-4b-heretic.q4pc [jev-9b-q4.vklm] [--gpu N] [--port N] [--kv-type f16|q8|q4]

Starts the server as a subprocess for each model, so it also checks that the program starts, answers and stops cleanly.
"""
import json, os, socket, subprocess, sys, tempfile, time, urllib.request, urllib.error

args = [a for i, a in enumerate(sys.argv[1:], 1) if not a.startswith("--") and sys.argv[i - 1] not in ("--gpu", "--port", "--kv-type")]
opt = lambda n, d: sys.argv[sys.argv.index(n) + 1] if n in sys.argv else d
exe, chat_model = args[0], args[1]
jev_model = args[2] if len(args) > 2 else None
gpu, port0 = opt("--gpu", "-1"), int(opt("--port", "18080"))
KV = ["--kv-type", opt("--kv-type", "auto")]   # the key/value cache format the servers run with (prefix cache snapshots must work with q8 / q4 too)
here = os.path.dirname(os.path.abspath(__file__))
fails = []


def check(cond, what, detail=""):
    print(("  ok    " if cond else "  FAIL  ") + what + (("  [" + str(detail) + "]") if detail != "" and not cond else ""))
    if not cond:
        fails.append(what)
    return cond


def free_port(p):
    while True:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
        p += 1


class Server:
    def __init__(self, model, port, extra=()):
        self.port = port
        self.err = tempfile.NamedTemporaryFile("w+b", delete=False, suffix=".log")
        self.p = subprocess.Popen([exe, "-m", model, "--gpu", gpu, "--serve", "127.0.0.1:%d" % port, *KV, *extra], stdout=subprocess.DEVNULL, stderr=self.err)
        t0 = time.time()
        while time.time() - t0 < 600:
            if self.p.poll() is not None:
                sys.exit("server exited: " + self.log()[-800:])
            try:
                self.get("/health")
                break
            except Exception:
                time.sleep(0.5)
        else:
            sys.exit("server did not start")

    def log(self):
        self.err.flush()
        return open(self.err.name, "rb").read().decode(errors="replace")

    def req(self, path, body=None, headers=None, raw=False):
        r = urllib.request.Request("http://127.0.0.1:%d%s" % (self.port, path), data=None if body is None else json.dumps(body).encode(),
                                   headers={"Content-Type": "application/json", **(headers or {})})
        f = urllib.request.urlopen(r, timeout=600)
        if raw:
            return f
        with f:
            return json.loads(f.read())

    get = req

    def post_err(self, path, body):
        try:
            self.req(path, body)
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())
        return 200, None

    def sse(self, path, body, headers=None):
        """yields (event, data) of a streaming response and the time of the first one"""
        t0 = time.time(); first = None; out = []
        with self.req(path, body, headers, raw=True) as f:
            ev = None
            for line in f:
                line = line.decode().rstrip("\n").rstrip("\r")
                if line.startswith("event:"):
                    ev = line[6:].strip()
                elif line.startswith("data:"):
                    d = line[5:].strip()
                    if first is None:
                        first = time.time() - t0
                    out.append((ev, d))
                    ev = None
        return out, first

    def stop(self):
        self.p.terminate()
        try:
            self.p.wait(10)
        except Exception:
            self.p.kill()


def timed(f):
    t = time.time(); r = f(); return r, time.time() - t


# ======================================================================================== chat model
print("== chat model: %s (--gpu %s)" % (chat_model, gpu))
S = Server(chat_model, free_port(port0))
mid = os.path.splitext(os.path.basename(chat_model))[0]
h = S.get("/health"); check(h.get("status") == "ok" and h.get("mode") == "chat" and h.get("model") == mid, "GET /health", h)
m = S.get("/v1/models"); check(m["object"] == "list" and m["data"][0]["id"] == mid, "GET /v1/models", m)
code, err = S.post_err("/v1/chat/completions", {"messages": []}); check(code == 400 and "error" in err, "empty messages -> 400", (code, err))
code, err = S.post_err("/v1/decide", {"question": "x"}); check(code == 400, "/v1/decide on a chat model -> 400", code)

B = {"model": mid, "temperature": 0, "reasoning_effort": "none", "seed": 1}
r = S.req("/v1/chat/completions", {**B, "messages": [{"role": "user", "content": "What is the capital of France? Answer in one word."}], "max_tokens": 24})
msg = r["choices"][0]["message"]
check(r["object"] == "chat.completion" and "paris" in (msg["content"] or "").lower(), "chat completion answers", msg)
u = r["usage"]
check(u["prompt_tokens"] > 5 and u["completion_tokens"] > 0 and u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"] and "cached_tokens" in u["prompt_tokens_details"], "usage fields", u)
check(r["choices"][0]["finish_reason"] in ("stop", "length"), "finish_reason", r["choices"][0]["finish_reason"])

# streaming == non-streaming (greedy)
ask = [{"role": "user", "content": "Count from 1 to 8, separated by commas."}]
r1 = S.req("/v1/chat/completions", {**B, "messages": ask, "max_tokens": 40})
ev, first = S.sse("/v1/chat/completions", {**B, "messages": ask, "max_tokens": 40, "stream": True, "stream_options": {"include_usage": True}})
datas = [d for _, d in ev]
check(datas[-1] == "[DONE]", "SSE ends with [DONE]")
chunks = [json.loads(d) for d in datas[:-1]]
text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
check(chunks[0]["choices"][0]["delta"].get("role") == "assistant", "first SSE chunk carries the role")
check(text == r1["choices"][0]["message"]["content"], "streamed text == non-streamed text", (text, r1["choices"][0]["message"]["content"]))
check(chunks[-1].get("usage", {}).get("completion_tokens", 0) > 0 and chunks[-2]["choices"][0]["finish_reason"] in ("stop", "length"), "SSE finish chunk + usage chunk")

# max_tokens / stop
r = S.req("/v1/chat/completions", {**B, "messages": ask, "max_tokens": 3})
check(r["choices"][0]["finish_reason"] == "length" and r["usage"]["completion_tokens"] <= 3, "max_tokens -> finish_reason length", r["choices"][0])
r = S.req("/v1/chat/completions", {**B, "messages": ask, "max_tokens": 40, "stop": [","]})
c = r["choices"][0]["message"]["content"]
check("," not in c and r["choices"][0]["finish_reason"] == "stop", "stop sequence cuts the answer", c)

# thinking
r = S.req("/v1/chat/completions", {"model": mid, "temperature": 0, "reasoning_effort": "high", "max_tokens": 200, "messages": [{"role": "user", "content": "What is 17 * 3?"}]})
msg = r["choices"][0]["message"]
check(bool(msg.get("reasoning_content")) or not msg["content"] is None, "reasoning_effort=high returns reasoning_content (or answers)", msg.get("reasoning_content", "")[:60])
print("      thinking:", repr((msg.get("reasoning_content") or "")[:70]), "| answer:", repr((msg["content"] or "")[:60]))

# ---- multi-turn prefix cache
SYS = "You are a careful assistant. " + " ".join("Background fact number %d: the %s river is %d km long." % (i, ["Nile", "Amazon", "Danube", "Rhine", "Volga"][i % 5], 100 + 37 * i) for i in range(70))
T1 = [{"role": "system", "content": SYS}, {"role": "user", "content": "Which river is mentioned in background fact number 3? Answer in a few words."}]
a1, t1 = timed(lambda: S.req("/v1/chat/completions", {**B, "messages": T1, "max_tokens": 30}))
c1 = a1["choices"][0]["message"]["content"]
p1 = a1["usage"]["prompt_tokens"]
print("      turn 1: prompt %d tokens, cached %d, %.2f s -> %r" % (p1, a1["usage"]["prompt_tokens_details"]["cached_tokens"], t1, c1))
check(p1 > 800, "long system prompt (%d tokens)" % p1)
T2 = T1 + [{"role": "assistant", "content": c1}, {"role": "user", "content": "And in fact number 4? Answer in a few words."}]
a2, t2 = timed(lambda: S.req("/v1/chat/completions", {**B, "messages": T2, "max_tokens": 30}))
cached2 = a2["usage"]["prompt_tokens_details"]["cached_tokens"]
c2 = a2["choices"][0]["message"]["content"]
print("      turn 2: prompt %d tokens, cached %d, %.2f s -> %r" % (a2["usage"]["prompt_tokens"], cached2, t2, c2))
check(cached2 >= p1, "turn 2 reuses the whole of turn 1 (prompt + answer)", (cached2, p1))
check(t2 < t1 * 0.6, "turn 2 is much faster than turn 1 (%.2f s vs %.2f s)" % (t2, t1))
# stream: TTFT of the cached turn
T3 = T2 + [{"role": "assistant", "content": c2}, {"role": "user", "content": "Thanks. Say goodbye in one word."}]
ev, first = S.sse("/v1/chat/completions", {**B, "messages": T3, "max_tokens": 12, "stream": True})
log = S.log()
check(first is not None and first < t1 * 0.6, "streaming TTFT of a cached turn is small (%.2f s)" % (first or -1))
# an edited earlier turn: back to the system prompt (snapshot), same answer as the first time
T2b = [T1[0], {"role": "user", "content": "Which river is mentioned in background fact number 8? Answer in a few words."}]
a3 = S.req("/v1/chat/completions", {**B, "messages": T2b, "max_tokens": 30})
c3 = a3["usage"]["prompt_tokens_details"]["cached_tokens"]
print("      edited turn: prompt %d tokens, cached %d" % (a3["usage"]["prompt_tokens"], c3))
check(0 < c3 < a3["usage"]["prompt_tokens"] and c3 > 500, "an edited turn restarts from the system-prompt snapshot", c3)
# consistency: turn 2 again after the state was changed = cache-hit answer
a2b = S.req("/v1/chat/completions", {**B, "messages": T2, "max_tokens": 30})
check(a2b["choices"][0]["message"]["content"] == c2, "same answer from a restored state as from the live one", (a2b["choices"][0]["message"]["content"], c2))
a1b = S.req("/v1/chat/completions", {**B, "messages": T1, "max_tokens": 30})
check(a1b["choices"][0]["message"]["content"] == c1, "same answer to the first question again", (a1b["choices"][0]["message"]["content"], c1))
check("cached" in log and "prefill" in log and "ttft" in log, "request log lines on stderr")

# ---- tools
tool = {"type": "function", "function": {"name": "get_weather", "description": "Get the current weather of a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "the city"}}, "required": ["city"]}}}
q = [{"role": "user", "content": "What is the weather in Paris right now? Use the tool."}]
code, err = S.post_err("/v1/chat/completions", {**B, "messages": q, "tools": [tool], "max_tokens": 1})
TOOLS = code == 200
if not TOOLS:
    check(code == 400 and "tool" in err["error"]["message"], "a model without the Qwen tool format answers tools with 400", err)
    print("      (no tool tests: this model does not use the Qwen3.5 / Qwen4 tool format)")
r = S.req("/v1/chat/completions", {**B, "messages": q, "tools": [tool], "max_tokens": 120}) if TOOLS else {"choices": [{"message": {}, "finish_reason": ""}]}
ch = r["choices"][0]
calls = ch["message"].get("tool_calls")
if not TOOLS:
    pass
elif check(bool(calls) and ch["finish_reason"] == "tool_calls", "model calls the tool (finish_reason tool_calls)", ch):
    fn = calls[0]["function"]
    args_ = json.loads(fn["arguments"])
    check(fn["name"] == "get_weather" and "paris" in args_.get("city", "").lower(), "tool call name + JSON arguments", fn)
    q2 = q + [{"role": "assistant", "content": None, "tool_calls": calls}, {"role": "tool", "tool_call_id": calls[0]["id"], "content": "Sunny, 21 C"}]
    r2 = S.req("/v1/chat/completions", {**B, "messages": q2, "tools": [tool], "max_tokens": 60})
    ans = r2["choices"][0]["message"]["content"] or ""
    check("21" in ans or "sunny" in ans.lower(), "answer after the tool result", ans)
    print("      tool call:", fn, "| after the result:", repr(ans[:70]), "| cached", r2["usage"]["prompt_tokens_details"]["cached_tokens"])
    ev, _ = S.sse("/v1/chat/completions", {**B, "messages": q, "tools": [tool], "max_tokens": 120, "stream": True})
    cs = [json.loads(d) for _, d in ev if d != "[DONE]"]
    tcs = [c["choices"][0]["delta"]["tool_calls"][0] for c in cs if c["choices"] and c["choices"][0]["delta"].get("tool_calls")]
    check(bool(tcs) and tcs[0]["function"]["name"] == "get_weather", "streamed tool call", tcs[:1])

# ======================================================================================== Anthropic
print("== Anthropic /v1/messages")
AB = {"model": mid, "max_tokens": 40, "temperature": 0, "system": "You are terse.", "messages": [{"role": "user", "content": "Capital of Italy? One word."}]}
S.req("/v1/chat/completions", {**B, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1})
r = S.req("/v1/messages", {**AB, "thinking": {"type": "disabled"}})
txt = "".join(b.get("text", "") for b in r["content"])
check(r["type"] == "message" and r["role"] == "assistant" and "rome" in txt.lower() and r["stop_reason"] in ("end_turn", "max_tokens"), "non-streaming message", r)
check(r["usage"]["output_tokens"] > 0 and "input_tokens" in r["usage"], "usage", r["usage"])
ev, _ = S.sse("/v1/messages", {**AB, "stream": True, "thinking": {"type": "disabled"}})
names = [e for e, _ in ev if e]
check(names[0] == "message_start" and names[-1] == "message_stop" and "content_block_start" in names and "content_block_delta" in names
      and "content_block_stop" in names and names[-2] == "message_delta", "streaming event order", names[:6] + ["..."] + names[-3:])
dtext = "".join(json.loads(d)["delta"].get("text", "") for e, d in ev if e == "content_block_delta")
check(dtext == txt, "streamed text == non-streamed text", (dtext, txt))
md = [json.loads(d) for e, d in ev if e == "message_delta"][0]
check(md["delta"]["stop_reason"] in ("end_turn", "max_tokens") and md["usage"]["output_tokens"] > 0, "message_delta", md)
atool = {"name": "get_weather", "description": "Get the current weather of a city.", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}
r = S.req("/v1/messages", {"model": mid, "max_tokens": 120, "temperature": 0, "tools": [atool], "thinking": {"type": "disabled"},
                           "messages": [{"role": "user", "content": "What is the weather in Paris right now? Use the tool."}]}) if TOOLS else {"content": [], "stop_reason": ""}
tu = [b for b in r["content"] if b["type"] == "tool_use"]
if not TOOLS:
    pass
elif check(bool(tu) and r["stop_reason"] == "tool_use", "tool_use block + stop_reason tool_use", r):
    check(tu[0]["name"] == "get_weather" and "paris" in tu[0]["input"].get("city", "").lower(), "tool_use input", tu[0])
    r2 = S.req("/v1/messages", {"model": mid, "max_tokens": 60, "temperature": 0, "tools": [atool], "thinking": {"type": "disabled"}, "messages": [
        {"role": "user", "content": "What is the weather in Paris right now? Use the tool."},
        {"role": "assistant", "content": r["content"]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tu[0]["id"], "content": "Sunny, 21 C"}]}]})
    ans = "".join(b.get("text", "") for b in r2["content"])
    check("21" in ans or "sunny" in ans.lower(), "answer after tool_result", ans)
    ev, _ = S.sse("/v1/messages", {"model": mid, "max_tokens": 120, "temperature": 0, "tools": [atool], "stream": True, "thinking": {"type": "disabled"},
                                   "messages": [{"role": "user", "content": "What is the weather in Paris right now? Use the tool."}]})
    starts = [json.loads(d)["content_block"]["type"] for e, d in ev if e == "content_block_start"]
    parts = "".join(json.loads(d)["delta"].get("partial_json", "") for e, d in ev if e == "content_block_delta")
    check("tool_use" in starts and "paris" in parts.lower(), "streamed tool_use (input_json_delta)", (starts, parts))
n = S.req("/v1/messages/count_tokens", {**AB})
check(n["input_tokens"] > 3, "count_tokens", n)
code, err = S.post_err("/v1/messages", {"model": mid, "max_tokens": 5, "messages": [{"role": "user", "content": [{"type": "image", "source": {}}]}]})
check(code == 400 and err["type"] == "error", "Anthropic error format", err)
S.stop()

# ======================================================================================== JEV
if jev_model:
    print("== JEV model: %s (--gpu %s)" % (jev_model, gpu))
    # the reference first: two copies of the 9B model on the GPU at once make Windows move the server's memory out of VRAM (slow)
    ref_in = os.path.join(here, "jev_examples.json")
    cli = subprocess.run([exe, "-m", jev_model, "--gpu", gpu, *KV, "--quiet", "--decide", ref_in], capture_output=True)
    ref = json.loads(cli.stdout)
    S = Server(jev_model, free_port(port0 + 1))
    h = S.get("/health"); check(h["mode"] == "decide", "GET /health mode decide", h)
    code, err = S.post_err("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}); check(code == 400, "chat on a decision model -> 400", code)
    body = json.load(open(os.path.join(here, "jev_examples.json"), encoding="utf-8"))
    http = S.req("/v1/decide", body)
    check(http == ref, "/v1/decide == --decide output (%d decisions)" % len(ref["results"]), "differs" if http != ref else "")
    one = {"state": "The server answered 200 OK in 40 ms.", "questions": [{"kind": "noul", "question": "Is the server healthy?"}]}
    for _ in range(3):
        S.req("/v1/decide", one)
    ts = []
    for _ in range(20):
        t = time.time(); r = S.req("/v1/decide", one); ts.append((time.time() - t) * 1e3)
    ts.sort()
    print("      /v1/decide latency over HTTP: median %.0f ms, min %.0f ms, max %.0f ms (20 requests, %s)" % (ts[10], ts[0], ts[-1], r["results"][0]["decision"]))
    check(r["results"][0]["probabilities"] and abs(sum(r["results"][0]["probabilities"]) - 1) < 1e-3, "probabilities sum to 1")
    code, err = S.post_err("/v1/decide", {"questions": [{"kind": "bogus", "question": "x"}], "state": "s"})
    check(code == 200, "bad question reported inside the result (HTTP 200)", code)
    S.stop()

print("\n" + ("ALL OK" if not fails else "FAILED: " + "; ".join(fails)))
sys.exit(1 if fails else 0)
