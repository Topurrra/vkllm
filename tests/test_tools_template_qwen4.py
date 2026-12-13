"""The prompt vkllm builds for a Qwen4 chat with tools must be token for token what Qwen4's
own encoder (encoding_qwen4.py from the model repo) gives.

  python tests/test_tools_template_qwen4.py VKLLM MODEL.vklm tokenizer.json encoding_qwen4.py FAKE_MCP WORK_DIR

The same conversations as test_tools_template.py (Qwen3.5). The encoder renders segments tagged
allow_special: the scaffolding recognizes the control tokens, data (tool JSON, tool answers)
does not, so a description cannot inject them. The tool JSON is written like Python's
json.dumps; the answers each get their own "tool" turn."""
import importlib.util
import json
import os
import subprocess
import sys

from tokenizers import Tokenizer

exe, model, tok_path, enc_path, fake, work = sys.argv[1:7]
spec = importlib.util.spec_from_file_location("encoding_qwen4", enc_path)
eq = importlib.util.module_from_spec(spec)
sys.modules["encoding_qwen4"] = eq   # dataclasses resolves the module by name
spec.loader.exec_module(eq)

full = Tokenizer.from_file(tok_path)
# allow_special=False: special-looking substrings stay plain bytes. The same tokenizer with
# the added (control) tokens removed encodes exactly that way.
dj = json.load(open(tok_path, encoding="utf-8"))
dj["added_tokens"] = []
data = Tokenizer.from_str(json.dumps(dj))


class Tok:
    def tokenize_segment(self, text, allow_special=False):
        return (full if allow_special else data).encode(text, add_special_tokens=False).ids

    def decode(self, ids, **kw):
        return full.decode(ids, **kw)


enc = eq.Qwen4ChatEncoder(Tok())
DESC = 'Adds a and b. Ünïcode, "quotes", a \\ backslash,\na new line and a <tool_call> word.'


def mcp_tools():
    p = subprocess.Popen([fake], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")

    def ask(i, method, params):
        p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": i, "method": method, "params": params}) + "\n")
        p.stdin.flush()
        while True:
            line = p.stdout.readline()
            try:
                m = json.loads(line)
            except ValueError:
                continue
            if m.get("id") == i:
                return m["result"]

    ask(1, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}})
    tools, cursor, i = [], None, 2
    while True:
        r = ask(i, "tools/list", {"cursor": cursor} if cursor else {})
        tools += r["tools"]
        cursor, i = r.get("nextCursor"), i + 1
        if not cursor:
            break
    p.stdin.close()
    p.wait()
    out = []
    for t in tools:
        desc = DESC if t["name"] == "add" else t["description"]
        out.append({"type": "function", "function": {"name": t["name"], "description": desc, "parameters": t["inputSchema"]}})
    return out


tools = mcp_tools()
cfg = os.path.join(work, "tmpl_tools_q4.json")
json.dump({"mcpServers": {"fake": {"command": fake}}, "vkllm": {"describe": {"add": DESC}}}, open(cfg, "w", encoding="utf-8"))
empty = os.path.join(work, "empty.ini")
open(empty, "w").close()

bad = 0
for system, thinking in [("Be brief.", True), ("", False), ("  Answer in Georgian.\n", True)]:
    dump = os.path.join(work, "tools_dump_q4.txt")
    cmd = [exe, "--config", empty, "-m", model, "--tools", cfg, "-p", "What time is it in Tbilisi?", "--tools-dump", dump,
           "--effort", "on" if thinking else "off", "--quiet"]
    if system:
        cmd += ["-s", system]
    subprocess.run(cmd, check=True, stderr=subprocess.DEVNULL)
    got = [list(map(int, l.split())) for l in open(dump).read().strip().split("\n")]
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": "What time is it in Tbilisi?"}]
    call = {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "get_time", "arguments": {"tz": "Asia/Tbilisi"}}}]}
    after = msgs + [call, {"role": "tool", "content": "21:30"}, {"role": "tool", "content": "second"}]
    first_segs = enc.encode(msgs, tools=tools, add_generation_prompt=True, enable_thinking=thinking)
    before_segs = enc.encode(msgs + [call], tools=tools, add_generation_prompt=False, enable_thinking=thinking)
    full_segs = enc.encode(after, tools=tools, add_generation_prompt=True, enable_thinking=thinking)
    # the tool answers start at the last im_end + newline of the assistant call turn
    assert [s.text for s in full_segs[:len(before_segs)]] == [s.text for s in before_segs]
    assert before_segs[-2].text == "<|im_end|>" and before_segs[-1].text == "\n"
    turn_segs = full_segs[len(before_segs) - 2:]
    for name, segs, ids in [("first prompt", first_segs, got[0]), ("tool answers", turn_segs, got[1])]:
        want = enc.to_tokens(segs)
        same = want == ids
        bad += not same
        print("   %-13s system=%-24r thinking=%-5s %d tokens: %s" % (name, system, thinking, len(want), "same" if same else "DIFFERENT"))
        if not same:
            k = next((i for i in range(min(len(want), len(ids))) if want[i] != ids[i]), min(len(want), len(ids)))
            print("     first difference at token %d:\n     encoder: %r\n     vkllm: %r" % (
                k, full.decode(want[max(0, k - 5):k + 5]), full.decode(ids[max(0, k - 5):k + 5])))
sys.exit(1 if bad else 0)