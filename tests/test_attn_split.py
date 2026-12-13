"""The GPU's position-split attention (decoding over a long context, see attn.comp) against the unsplit kernel and the CPU.

  python tests/test_attn_split.py VKLLM_EXE MODEL.vklm [--gpu N]

A text of ~1,500 tokens is fed 64 rows at a time (one workgroup per head and row: the unsplit kernel) and 4 rows at a time (a long context with few rows:
the split kernel), on the GPU; both must give the same next-word distributions (KL ~ 0). The CPU result is shown for reference (it rounds
activations to 8 bits, so it differs a little more). Needs numpy.
"""
import os, subprocess, sys, tempfile
import numpy as np

exe, model = sys.argv[1:3]
gpu = sys.argv[sys.argv.index("--gpu") + 1] if "--gpu" in sys.argv else "-1"
w = tempfile.mkdtemp(prefix="vkllm_split_")
para = ("The Treaty of Westphalia in 1648 ended the Thirty Years' War and is often described as the origin of the modern system of sovereign states. "
        "In mathematics, a prime number is a natural number greater than one that has no positive divisors other than one and itself. "
        "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n"
        "The mitochondrion is an organelle found in most eukaryotic cells; it generates most of the cell's supply of adenosine triphosphate. ")
text = "".join("%s(paragraph %d) " % (para, i) for i in range(1, 12))
open(os.path.join(w, "t.txt"), "w", encoding="utf-8").write(text)
r = subprocess.run([exe, "-m", model, "--gpu", "0", "--tokenize-file", os.path.join(w, "t.txt")], capture_output=True, text=True)
ids = r.stdout.split()[:1500]
if len(ids) < 1100:
    sys.exit("the text is too short (%d tokens)" % len(ids))
open(os.path.join(w, "ids.txt"), "w").write(" ".join(ids))
empty = os.path.join(w, "empty.ini"); open(empty, "w").close()


def run(name, g, b):
    out = os.path.join(w, name + ".bin")
    r = subprocess.run([exe, "--config", empty, "-m", model, "--gpu", g, "-b", str(b), "-c", "2048", "--logits-test", os.path.join(w, "ids.txt"), out],
                       capture_output=True, text=True)
    if r.returncode:
        sys.exit(name + " failed: " + r.stderr[-300:])
    return np.fromfile(out, np.float32).reshape(len(ids), -1).astype(np.float64)


def lsm(x):
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


a, b, c = run("gpu_b64", gpu, 64), run("gpu_b4", gpu, 4), run("cpu", "0", 64)


def cmp(x, y, label):
    lx, ly = lsm(x), lsm(y)
    kl = (np.exp(lx) * (lx - ly)).sum(1)
    print("%-34s mean KL %.6f, max %.5f, same top word %.1f%%, max score difference %.4f x std"
          % (label, kl.mean(), kl.max(), 100 * (x.argmax(1) == y.argmax(1)).mean(), np.abs(x - y).max() / x.std()))
    return kl.mean()


k = cmp(a, b, "GPU 64 rows vs 4 rows (split)")
cmp(c, b, "CPU vs GPU 4 rows (split)")
ok = k < 1e-4
print("OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
