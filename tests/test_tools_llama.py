"""Tool calling with MiniCPM5's chat format (<function name="..."><param name="...">...</param></function>) or Llama 3.1+'s ({"name": ..., "parameters": ...}): the
prompts vkllm writes for a conversation with tool descriptions, calls and answers against the model's chat template (apply_chat_template, token for token),
through the server.

  python tests/test_tools_llama.py VKLLM_EXE MODEL.vklm MODEL_DIR
"""
import json, os, subprocess, sys, tempfile, time, urllib.request
from transformers import AutoTokenizer

exe, model, mdir = sys.argv[1:4]
tok = AutoTokenizer.from_pretrained(mdir)
work = tempfile.mkdtemp(prefix="vkllm_tools_")
empty = os.path.join(work, "empty.ini"); open(empty, "w").close()
dump = os.path.join(work, "dump.txt")
port = 19700
srv = subprocess.Popen([exe, "--config", empty, "-m", model, "--serve", "--port", str(port), "-c", "4096", "-t", "2", "--gpu", "0"],
                       env=dict(os.environ, VKLLM_SERVER_DUMP=dump), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
bad = 0
llama3 = "<|start_header_id|>" in (tok.chat_template or "")   # Llama 3.1+: one call per message, no thinking switch
tools = [
    {"type": "function", "function": {"name": "get_weather", "description": "Get the weather of a city",
                                       "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "the city"},
                                                                                      "days": {"type": "integer"}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "run_code", "description": "Run a script",
                                       "parameters": {"type": "object", "properties": {"code": {"type": "string"}, "flags": {"type": "array", "items": {"type": "string"}},
                                                                                      "opts": {"type": "object"}, "fast": {"type": "boolean"}}, "required": ["code"]}}},
]
convs_xml = {
    "tools, one question": [{"role": "user", "content": "What is the weather in Paris?"}],
    "system + tools": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather in Rome for 3 days?"}],
    "a call and its answer": [
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"city": "Paris", "days": 2})}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "Sunny, 21 C"},
    ],
    "text + two calls, odd values": [
        {"role": "user", "content": "Do things."},
        {"role": "assistant", "content": "Let me check.", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"city": "A & B", "days": 3})}},
            {"id": "c2", "type": "function", "function": {"name": "run_code", "arguments": json.dumps({"code": "print(1)\nprint(2)", "flags": ["-v", "-q"], "opts": {"a": 1, "b": "x"}, "fast": True})}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "Rain"},
        {"role": "tool", "tool_call_id": "c2", "content": "1\n2"},
        {"role": "user", "content": "Thanks! And tomorrow?"},
    ],
}


convs_l3 = {
    "tools, one question": [{"role": "user", "content": "What is the weather in Paris?"}],
    "system + tools": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "  Weather in Rome for 3 days?  "}],
    "a call and its answer": [
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"city": "Paris", "days": 2})}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "Sunny, 21 C"},
    ],
    "two rounds": [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "run_code", "arguments": json.dumps({"code": "print(1)\nprint(2)", "flags": ["-v"], "opts": {"a": 1, "b": "x"}, "fast": True})}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "1\n2"},
        {"role": "assistant", "content": "It is sunny."},
        {"role": "user", "content": "And in Rome?"},
    ],
}
convs = convs_l3 if llama3 else convs_xml


def post(body):
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=300).read())


def hf_messages(msgs):
    out = []
    for m in msgs:
        m = dict(m)
        if m.get("tool_calls"):
            m["tool_calls"] = [{"id": c["id"], "type": "function", "function": {"name": c["function"]["name"], "arguments": json.loads(c["function"]["arguments"])}} for c in m["tool_calls"]]
        out.append(m)
    return out


try:
    for _ in range(100):
        try: urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=2).read(); break
        except Exception: time.sleep(0.5)
    for name, msgs in convs.items():
        for eff, think in ((("none", False),) if llama3 else (("none", False), ("high", True))):
            if os.path.exists(dump): os.remove(dump)
            post({"messages": msgs, "tools": tools, "max_tokens": 1, "temperature": 0, "reasoning_effort": eff})
            got = [int(x) for x in open(dump).read().split()]
            text = tok.apply_chat_template(hf_messages(msgs), tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=think)
            want = tok(text, add_special_tokens=False)["input_ids"]
            same = got == want
            bad += not same
            print("   %-34s %-12s %s" % (name, "" if llama3 else "thinking " + ("on" if think else "off"), "same (%d tokens)" % len(want) if same else "DIFFERENT"))
            if not same:
                i = next((k for k in range(min(len(got), len(want))) if got[k] != want[k]), min(len(got), len(want)))
                print("     first difference at token", i, "\n     want", [tok.convert_ids_to_tokens(t) for t in want[max(0, i - 4):i + 8]], "\n     got ", [tok.convert_ids_to_tokens(t) for t in got[max(0, i - 4):i + 8]])
finally:
    srv.terminate()
print("FAIL" if bad else "ALL OK")
sys.exit(1 if bad else 0)
