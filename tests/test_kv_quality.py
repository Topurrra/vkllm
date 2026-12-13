"""KV cache quality: f16 vs q8 vs q4 on one text (teacher-forced), through vkllm --logits-test.

  python tests/test_kv_quality.py bin\vkllm.exe MODEL.vklm TEXT.txt [--gpu N] [--ctx N]

Prints, per KV type: perplexity of the text, KL(f16 || type) averaged over the positions, and how often the most likely word is the same.
"""
import os, subprocess, sys, tempfile
import numpy as np
args = [a for i, a in enumerate(sys.argv[1:], 1) if not a.startswith("--") and sys.argv[i - 1] not in ("--gpu", "--ctx", "--max")]
exe, model, text = args[:3]
opt = lambda n, d: sys.argv[sys.argv.index(n) + 1] if n in sys.argv else d
gpu, ctx, mx = opt("--gpu", "-1"), opt("--ctx", "8192"), int(opt("--max", "1100"))
d = tempfile.mkdtemp()
ids = [int(x) for x in subprocess.run([exe, "-m", model, "--gpu", "0", "--tokenize-file", text], capture_output=True).stdout.split()][:mx]
idf = os.path.join(d, "ids.txt"); open(idf, "w").write(" ".join(map(str, ids)))
n = len(ids)
def run(kv):
    out = os.path.join(d, "lg_%s.bin" % kv)
    r = subprocess.run([exe, "-m", model, "--gpu", gpu, "--kv-type", kv, "-c", ctx, "--logits-test", idf, out], capture_output=True)
    if r.returncode: sys.exit("failed: " + r.stderr.decode(errors="replace")[-400:])
    info = [l for l in r.stderr.decode(errors="replace").splitlines() if "kv:" in l]
    return np.memmap(out, np.float32, "r").reshape(n, -1), (info[0].split("kv:")[1].strip() if info else "")
def logsm(x):
    x = x.astype(np.float64); m = x.max(1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))
ref, i0 = run("f16"); res = {"f16": ref}
print("tokens %d, model %s, --gpu %s" % (n, os.path.basename(model), gpu)); print("  f16: %s" % i0)
nxt = np.array(ids[1:])
def stats(lg):
    nll = []; 
    for s in range(0, n - 1, 128):
        e = min(n - 1, s + 128); lp = logsm(lg[s:e]); nll.append(-lp[np.arange(e - s), nxt[s:e]])
    return float(np.exp(np.concatenate(nll)[32:].mean()))
base = stats(ref)
print("  %-4s perplexity %.4f" % ("f16", base))
for kv in ("q8", "q4"):
    lg, info = run(kv)
    kls = []; same = 0; cnt = 0
    for s in range(32, n - 1, 128):
        e = min(n - 1, s + 128); a = logsm(ref[s:e]); b = logsm(lg[s:e])
        kls.append((np.exp(a) * (a - b)).sum(1)); same += int((a.argmax(1) == b.argmax(1)).sum()); cnt += e - s
    p = stats(lg)
    print("  %-4s perplexity %.4f (%+.2f%%)  mean KL(f16||%s) %.5f  same top word %.1f%%   [%s]" % (kv, p, 100 * (p / base - 1), kv, float(np.concatenate(kls).mean()), 100 * same / cnt, info))
