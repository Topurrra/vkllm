#!/usr/bin/env python3
"""Coding sanity check: 6 small function-writing prompts, greedy, the answers' code is run against asserts.
usage: code_sanity.py EXE MODEL [MODEL ...] [--gpu N]"""
import os, re, subprocess, sys, tempfile

TASKS = [
    ("is_prime", "Write a Python function is_prime(n) that returns True if n is prime. Reply with one python code block only.",
     "assert is_prime(2) and is_prime(97) and not is_prime(1) and not is_prime(91) and not is_prime(0)"),
    ("fib", "Write a Python function fib(n) returning the n-th Fibonacci number (fib(0)=0, fib(1)=1), iteratively. One python code block only.",
     "assert fib(0)==0 and fib(1)==1 and fib(10)==55 and fib(30)==832040"),
    ("rle_encode", "Write a Python function rle_encode(s) that run-length encodes a string, e.g. 'aaabcc' -> 'a3b1c2'. One python code block only.",
     "assert rle_encode('aaabcc')=='a3b1c2' and rle_encode('')=='' and rle_encode('z')=='z1'"),
    ("merge_intervals", "Write a Python function merge_intervals(iv) that merges overlapping [start, end] intervals and returns them sorted. One python code block only.",
     "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]])==[[1,6],[8,10],[15,18]] and merge_intervals([[1,4],[4,5]])==[[1,5]] and merge_intervals([])==[]"),
    ("longest_common_prefix", "Write a Python function longest_common_prefix(words) returning the longest common prefix of a list of strings. One python code block only.",
     "assert longest_common_prefix(['flower','flow','flight'])=='fl' and longest_common_prefix(['dog','car'])=='' and longest_common_prefix(['a'])=='a'"),
    ("roman_to_int", "Write a Python function roman_to_int(s) converting a Roman numeral to an integer. One python code block only.",
     "assert roman_to_int('MCMXCIV')==1994 and roman_to_int('III')==3 and roman_to_int('LVIII')==58"),
]

def main():
    argv = sys.argv[1:]
    gpu = "-1"
    if "--gpu" in argv:
        i = argv.index("--gpu"); gpu = argv[i + 1]; del argv[i:i + 2]
    exe, models = argv[0], argv[1:]
    tmp = tempfile.mkdtemp(); ini = os.path.join(tmp, "empty.ini"); open(ini, "w").close()
    for m in models:
        ok = 0; notes = []
        for name, prompt, check in TASKS:
            r = subprocess.run([exe, "--config", ini, "-m", m, "--gpu", gpu, "--temp", "0", "--effort", "off", "--presence-penalty", "0",
                                "-n", "400", "--quiet", "-p", prompt], capture_output=True, text=True)
            code = re.search(r"```(?:python)?\n(.*?)```", r.stdout, re.S)
            src = code.group(1) if code else r.stdout
            f = os.path.join(tmp, "t.py"); open(f, "w", encoding="utf-8").write(src + "\n" + check + "\n")
            try:
                good = subprocess.run([sys.executable, f], capture_output=True, timeout=20).returncode == 0
            except subprocess.TimeoutExpired:
                good = False
            ok += good; notes.append(name + (" ok" if good else " FAIL"))
        print("%-42s %d/%d  (%s)" % (os.path.basename(m), ok, len(TASKS), ", ".join(notes)), flush=True)

main()
