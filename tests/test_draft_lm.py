#!/usr/bin/env python3
"""Draft-model test: a small .vklm model drafts for the main model; the answer must be identical
to the answer without a draft (greedy), on the CPU and the GPU, in the CLI.
usage: test_draft_lm.py <vkllm.exe> <main.vklm> <draft.vklm> [<draft2.vklm> ...]"""
import subprocess, sys, re
exe, main = sys.argv[1], sys.argv[2]
drafts = sys.argv[3:]
prompts = ["Write a short story about a robot who learns to paint.",
           "List five facts about the planet Mars, one per line.",
           "Explain what a hash table is.",
           "Count from 1 to 30 separated by commas."]
def run(gpu, draft, p, k=4, extra=()):
    cmd = [exe, "-m", main, "--gpu", str(gpu), "--temp", "0", "-n", "100", "-p", p, "--no-mtp"]
    if draft: cmd += ["--draft-model", draft, "--draft-tokens", str(k)]
    cmd += list(extra)
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.stdout.replace("\r", ""), r.stderr
bad = 0
for gpu in (0, -1):
    for d in drafts:
        for k in (1, 4):
            for p in prompts:
                a, _ = run(gpu, None, p)
                b, err = run(gpu, d, p, k)
                m = re.search(r"draft model: (\d+)% of guesses right", err + b)
                sp = re.findall(r"answer: \d+ tokens, ([\d.]+) tok/s", err + b)
                ok = a == b
                bad += not ok
                print(("OK  " if ok else "FAIL"), "gpu", gpu, "draft", d.split("\\")[-1], "K", k, "|", p[:30], "| right:", m.group(1) + "%" if m else "-", "| tok/s", sp[-1] if sp else "?")
                if not ok:
                    print("  A:", repr(a[:200])); print("  B:", repr(b[:200]))
print("ALL OK" if not bad else "FAILURES: %d" % bad)
sys.exit(1 if bad else 0)
