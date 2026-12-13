"""The prompt vkllm builds for a chat with tools must be token for token what Qwen3.5's own
chat template (rendered with jinja2, tokenized with Hugging Face tokenizers) gives.

  python tests/test_tools_template.py VKLLM MODEL.vklm tokenizer.json chat_template.jinja FAKE_MCP WORK_DIR

The tools come from tests/fake_mcp, which this script also asks itself (as an MCP client), so
the tool descriptions are checked too: JSON written like Python's json.dumps, escapes, order."""
import json
import os
import subprocess
import sys

import jinja2
from tokenizers import Tokenizer

exe, model, tok_path, tpl_path, fake, work = sys.argv[1:7]
tok = Tokenizer.from_file(tok_path)
env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
env.filters["tojson"] = lambda x, indent=None, separators=None, sort_keys=False: json.dumps(
    x, ensure_ascii=False, indent=indent, separators=separators, sort_keys=sort_keys)


def _raise(msg):
    raise Exception(msg)


env.globals["raise_exception"] = _raise
tpl = env.from_string(open(tpl_path, encoding="utf-8").read())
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
cfg = os.path.join(work, "tmpl_tools.json")
json.dump({"mcpServers": {"fake": {"command": fake}}, "vkllm": {"describe": {"add": DESC}}}, open(cfg, "w", encoding="utf-8"))
empty = os.path.join(work, "empty.ini")
open(empty, "w").close()

bad = 0
for system, thinking in [("Be brief.", True), ("", False), ("  Answer in Georgian.\n", True)]:
    dump = os.path.join(work, "tools_dump.txt")
    cmd = [exe, "--config", empty, "-m", model, "--tools", cfg, "-p", "What time is it in Tbilisi?", "--tools-dump", dump,
           "--effort", "on" if thinking else "off", "--quiet"]
    if system:
        cmd += ["-s", system]
    subprocess.run(cmd, check=True, stderr=subprocess.DEVNULL)
    got = [list(map(int, l.split())) for l in open(dump).read().strip().split("\n")]
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": "What time is it in Tbilisi?"}]
    first = tpl.render(messages=msgs, tools=tools, add_generation_prompt=True, enable_thinking=thinking)
    call = {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "get_time", "arguments": {"tz": "Asia/Tbilisi"}}}]}
    before = tpl.render(messages=msgs + [call], tools=tools, add_generation_prompt=False, enable_thinking=thinking)
    full = tpl.render(messages=msgs + [call, {"role": "tool", "content": "21:30"}, {"role": "tool", "content": "second"}],
                      tools=tools, add_generation_prompt=True, enable_thinking=thinking)
    assert full.startswith(before) and before.endswith("<|im_end|>\n")
    turn = full[len(before) - len("<|im_end|>\n"):]
    for name, text, ids in [("first prompt", first, got[0]), ("tool answers", turn, got[1])]:
        want = tok.encode(text, add_special_tokens=False).ids
        same = want == ids
        bad += not same
        print("   %-13s system=%-24r thinking=%-5s %d tokens: %s" % (name, system, thinking, len(want), "same" if same else "DIFFERENT"))
        if not same:
            k = next((i for i in range(min(len(want), len(ids))) if want[i] != ids[i]), min(len(want), len(ids)))
            print("     first difference at token %d:\n     template: %r\n     vkllm:  %r" % (
                k, tok.decode(want[max(0, k - 5):k + 5]), tok.decode(ids[max(0, k - 5):k + 5])))
sys.exit(1 if bad else 0)
