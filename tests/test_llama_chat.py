"""The prompts vkllm writes for a Llama-style model (ChatML like MiniCPM5-1B, or Llama-3 headers) against the model's official chat template
(transformers' apply_chat_template), token for token: one turn with and without a system prompt and in every thinking state, and a
multi-turn conversation sent to the server (VKLLM_SERVER_DUMP keeps the ids of the prompt it rendered).

  python tests/test_llama_chat.py VKLLM_EXE MODEL.vklm MODEL_DIR [--no-system]

--no-system: the template has no system prompt (Mistral v0.1 / v0.2): only conversations without one are tested.

MODEL_DIR: the Hugging Face folder of the model (tokenizer.json, tokenizer_config.json, chat_template.jinja).
Run it with a Python that has transformers.
"""
import json, os, subprocess, sys, tempfile, time, urllib.request
from transformers import AutoTokenizer

exe, model, mdir = sys.argv[1:4]
tok = AutoTokenizer.from_pretrained(mdir)
tpl = tok.chat_template or ""
has_think = "enable_thinking" in tpl
work = tempfile.mkdtemp(prefix="vkllm_chat_")
empty = os.path.join(work, "empty.ini"); open(empty, "w").close()
bad = 0


def want(msgs, think):
    kw = {} if think is None else {"enable_thinking": think}
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
    return tok(text, add_special_tokens=False)["input_ids"]


def report(label, got, ref):
    global bad
    same = got == ref
    bad += not same
    print("   %-46s %s" % (label, "same (%d tokens)" % len(ref) if same else "DIFFERENT"))
    if not same:
        print("     want", [tok.convert_ids_to_tokens(i) for i in ref][:60])
        print("     got ", [tok.convert_ids_to_tokens(i) for i in got][:60])


print("== one turn (--prompt-dump)")
Q = "What is 12345 + 678?"
states = [("on", True), ("off", False), ("auto", None)] if has_think else [("auto", None)]
for system in ("",) if "--no-system" in sys.argv else ("", "You are a helpful assistant."):
    for eff, think in states:
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": Q}]
        out = os.path.join(work, "ids.txt")
        if os.path.exists(out): os.remove(out)
        subprocess.run([exe, "--config", empty, "-m", model, "-t", "1", "-c", "256", "-s", system, "--effort", eff, "-p", Q, "--prompt-dump", out], capture_output=True)
        got = [int(x) for x in open(out).read().split()] if os.path.exists(out) else []
        report("system %-3s thinking %s" % ("yes" if system else "no", eff), got, want(msgs, think))

print("== several turns (server)")
port = 19400
dump = os.path.join(work, "dump.txt")
env = dict(os.environ, VKLLM_SERVER_DUMP=dump)
srv = subprocess.Popen([exe, "--config", empty, "-m", model, "--serve", "--port", str(port), "-c", "1024", "-t", "2", "--gpu", "0"], env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(100):
        try:
            urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=2).read(); break
        except Exception:
            time.sleep(0.5)
    convs = {
        "user, assistant, user": [{"role": "user", "content": "Hi there!"}, {"role": "assistant", "content": "Hello! How can I help you today?"},
                                  {"role": "user", "content": "Tell me a joke about cats."}],
        "system + 2 rounds, odd spacing": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "  What is 2+2?  "},
                                           {"role": "assistant", "content": "4\n"}, {"role": "user", "content": "And 3+3?\n"},
                                           {"role": "assistant", "content": "6"}, {"role": "user", "content": "Thanks."}],
    }
    for name, msgs in convs.items():
        if "--no-system" in sys.argv and msgs[0]["role"] == "system":
            continue
        for eff, think in states:
            body = {"messages": msgs, "max_tokens": 1, "temperature": 0}
            if eff != "auto":
                body["reasoning_effort"] = "high" if eff == "on" else "none"
            if os.path.exists(dump): os.remove(dump)
            req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, json.dumps(body).encode(), {"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=120).read()
            got = [int(x) for x in open(dump).read().split()]
            report("%s, thinking %s" % (name, eff), got, want(msgs, think))
finally:
    srv.terminate()
print("FAIL" if bad else "ALL OK")
sys.exit(1 if bad else 0)
