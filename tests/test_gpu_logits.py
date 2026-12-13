"""CPU against GPU on one model: runs a fixed text through the model on both and compares the full next-word
distributions (the strictest check of a GPU path: a wrong router, norm or scale shows up as a large KL).

  python tests/test_gpu_logits.py bin\\vkllm.exe minicpm5-15b.q4pc [--gpu N]

Measured on MiniCPM5-15B (RTX 4060, this text = 181 tokens): mean KL(cpu||gpu) 0.0047, top-1 equal 96.7%, perplexity 5.03 vs 5.13.
Passes below mean KL 0.03 and top-1 agreement above 90%. Needs numpy.
"""
import os, subprocess, sys, tempfile
import numpy as np

exe, model = sys.argv[1:3]
gpu = sys.argv[sys.argv.index("--gpu") + 1] if "--gpu" in sys.argv else "-1"
TEXT = ("The Treaty of Westphalia in 1648 ended the Thirty Years' War and is often described as the origin of the modern system of "
        "sovereign states. In mathematics, a prime number is a natural number greater than one that has no positive divisors other than "
        "one and itself. def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n"
        "The mitochondrion is an organelle found in most eukaryotic cells; it generates most of the cell's supply of adenosine triphosphate. "
        "\u5317\u4eac\u662f\u4e2d\u534e\u4eba\u6c11\u5171\u548c\u56fd\u7684\u9996\u90fd\uff0c\u4e5f\u662f\u5168\u56fd\u7684\u653f\u6cbb\u548c\u6587\u5316\u4e2d\u5fc3\u3002 "
        "When the committee met on Tuesday, the chair proposed that the budget for the next fiscal year be increased by four percent, which "
        "several members opposed on the grounds that revenue forecasts had been revised downward twice since the spring.")
d = tempfile.mkdtemp()
txt, ids = os.path.join(d, "t.txt"), os.path.join(d, "ids.txt")
open(txt, "w", encoding="utf-8").write(TEXT)
r = subprocess.run([exe, "-m", model, "--gpu", "0", "--tokenize-file", txt], capture_output=True)
open(ids, "wb").write(r.stdout)
tok = [int(x) for x in r.stdout.split()]
out = {}
for name, g in (("cpu", "0"), ("gpu", gpu)):
    out[name] = os.path.join(d, name + ".bin")
    r = subprocess.run([exe, "-m", model, "--gpu", g, "--logits-test", ids, out[name]], capture_output=True)
    if r.returncode:
        sys.exit("%s run failed: %s" % (name, r.stderr.decode(errors="replace")[-400:]))
n = len(tok)
a = np.fromfile(out["cpu"], np.float32).reshape(n, -1).astype(np.float64)
b = np.fromfile(out["gpu"], np.float32).reshape(n, -1).astype(np.float64)
def lsm(x):
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))
la, lb = lsm(a), lsm(b)
kl = (np.exp(la) * (la - lb)).sum(1)
top = float((a.argmax(1) == b.argmax(1)).mean())
nll = lambda l: -np.mean([l[i, tok[i + 1]] for i in range(n - 1)])
print("%d positions: mean KL(cpu||gpu) %.5f (max %.4f), top-1 equal %.3f, perplexity cpu %.2f gpu %.2f"
      % (n, kl.mean(), kl.max(), top, np.exp(nll(la)), np.exp(nll(lb))))
ok = kl.mean() < 0.03 and top > 0.9
print("OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
