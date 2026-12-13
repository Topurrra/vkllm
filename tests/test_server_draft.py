"""vkllm --serve with a draft .vklm model: the answers (temperature 0) must be the same as without the draft, over several turns
(prefix-cache reuse, a conversation that is cut back, a different one, streaming).

  python tests/test_server_draft.py VKLLM_EXE MODEL.vklm DRAFT.vklm [--gpu N] [--port N]
"""
import json, os, subprocess, sys, tempfile, time, urllib.request

exe, model, draft = sys.argv[1:4]
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
gpu, port = arg("--gpu", "-1"), int(arg("--port", "19600"))
empty = os.path.join(tempfile.mkdtemp(prefix="vkllm_srv_"), "empty.ini"); open(empty, "w").close()


def post(port, body, stream=False):
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = urllib.request.urlopen(req, timeout=300)
    if not stream: return json.loads(r.read())["choices"][0]["message"]["content"]
    text = ""
    for line in r:
        line = line.decode().strip()
        if line.startswith("data: ") and line != "data: [DONE]":
            d = json.loads(line[6:])["choices"]
            if d and d[0]["delta"].get("content"): text += d[0]["delta"]["content"]
    return text


def session(port_, extra):
    srv = subprocess.Popen([exe, "--config", empty, "-m", model, "--serve", "--port", str(port_), "--gpu", gpu, "-c", "4096", "--no-mtp"] + extra,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    out = []
    try:
        for _ in range(240):
            try: urllib.request.urlopen("http://127.0.0.1:%d/health" % port_, timeout=2).read(); break
            except Exception: time.sleep(0.5)
        base = {"max_tokens": 80, "temperature": 0}
        m = [{"role": "user", "content": "Tell me about the moon in a few sentences."}]
        a1 = post(port_, dict(base, messages=m)); out.append(a1)
        m2 = m + [{"role": "assistant", "content": a1}, {"role": "user", "content": "And what about Mars?"}]
        a2 = post(port_, dict(base, messages=m2)); out.append(a2)              # prefix reuse
        out.append(post(port_, dict(base, messages=m)))                         # cut back to the first question
        out.append(post(port_, dict(base, messages=[{"role": "user", "content": "Count from 1 to 20."}])))   # a different conversation
        out.append(post(port_, dict(base, messages=m2, stream=True), stream=True))   # streaming
    finally:
        srv.terminate()
        try: srv.wait(10)
        except Exception: srv.kill()
    return out


a = session(port, [])
b = session(port + 1, ["--draft-model", draft, "--draft-tokens", "4"])
bad = 0
for i, (x, y) in enumerate(zip(a, b)):
    good = x == y and len(x) > 10
    bad += not good
    print("  %-5s turn %d %r" % ("ok" if good else "FAIL", i, x[:60]))
    if not good: print("    with draft:", repr(y[:120]))
print("ALL OK" if not bad else "FAILURES: %d" % bad)
sys.exit(1 if bad else 0)
