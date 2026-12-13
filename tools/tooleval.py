"""A small check of how well a model calls tools: runs vkllm on tasks with known right calls
and counts how many calls were right, wrong, or not in the right format.

  python tools/tooleval.py VKLLM MODEL.vklm TOOLS.json [extra vkllm options...]

TOOLS.json must offer the tools of tests/fake_mcp (get_time, add, set_mode, remember).
Example: compare with and without the format filter:
  python tools/tooleval.py ./vkllm model.vklm tools.json --tool-filter on
  python tools/tooleval.py ./vkllm model.vklm tools.json --tool-filter off
"""
import json
import re
import subprocess
import sys
import time

TASKS = [
    ("What time is it in Tokyo right now?", "get_time", lambda a: "tokyo" in str(a.get("tz", "")).lower()),
    ("What's the current time in New York?", "get_time", lambda a: "new_york" in str(a.get("tz", "")).lower()),
    ("Use the tool to add 17 and 25.", "add", lambda a: sorted([a.get("a"), a.get("b")]) == [17, 25]),
    ("Compute 123456 + 654321 with the add tool.", "add", lambda a: sorted([a.get("a"), a.get("b")]) == [123456, 654321]),
    ("What is -40 plus 72? Use the tool.", "add", lambda a: sorted([a.get("a"), a.get("b")]) == [-40, 72]),
    ("Switch to slow mode.", "set_mode", lambda a: a.get("mode") == "slow"),
    ("Set the mode to fast and make it loud.", "set_mode", lambda a: a.get("mode") == "fast" and a.get("loud") is True),
    ("Please set fast mode, quietly (not loud), at level 0.25.", "set_mode",
     lambda a: a.get("mode") == "fast" and a.get("loud") is False and a.get("level") == 0.25),
    ("Remember these two facts: the sky is blue, and grass is green.", "remember",
     lambda a: isinstance(a.get("facts"), list) and len(a["facts"]) == 2),
    ("Store this fact for later: my cat is called Tsitsi.", "remember",
     lambda a: "tsitsi" in json.dumps(a).lower()),
    ("I'm in Tbilisi. What time is it here?", "get_time", lambda a: "tbilisi" in str(a.get("tz", "")).lower()),
    ("Set slow mode at level 3.", "set_mode", lambda a: a.get("mode") == "slow" and a.get("level") == 3),
]


def first_call(text):
    """The first '[running NAME(args)]' line, or a format error."""
    for line in text.splitlines():
        if "[the tool call was not understood" in line:
            return "format", None, None
        m = re.search(r"\[running ([A-Za-z0-9_]+)\((.*)\)\]", line)
        if m:
            args = {}
            for part in re.finditer(r'([A-Za-z0-9_]+)=((?:"(?:[^"\\]|\\.)*")|\[[^\]]*\]|\{[^}]*\}|[^,]+)(?:, |$)', m.group(2)):
                try:
                    args[part.group(1)] = json.loads(part.group(2))
                except ValueError:
                    args[part.group(1)] = part.group(2)
            return "call", m.group(1), args
    return "none", None, None


def main():
    exe, model, tools = sys.argv[1:4]
    extra = sys.argv[4:]
    right = wrong = fmt = none = 0
    t0 = time.time()
    for prompt, want, check in TASKS:
        cmd = [exe, "-m", model, "--tools", tools, "--tool-approval", "allow", "--tool-max-calls", "1",
               "--effort", "off", "-n", "300", "-p", prompt] + extra
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
            text = out.stderr + out.stdout
        except subprocess.TimeoutExpired as e:   # counted by its first call, if it made one
            text = "".join(x.decode("utf-8", "replace") if isinstance(x, bytes) else (x or "") for x in (e.stderr, e.stdout))
            print("  (timed out after 600 s)")
        kind, name, args = first_call(text)
        ok = kind == "call" and name == want and check(args)
        right += ok
        wrong += kind == "call" and not ok
        fmt += kind == "format"
        none += kind == "none"
        print("  %-5s %-62s %s" % ("ok" if ok else kind if kind != "call" else "wrong", prompt[:62],
                                   "" if ok or kind != "call" else "%s %s" % (name, json.dumps(args))))
    n = len(TASKS)
    print("right %d/%d, wrong call %d, bad format %d, no call %d (%.0f s)" % (right, n, wrong, fmt, none, time.time() - t0))


if __name__ == "__main__":
    main()
