#!/usr/bin/env python3
"""Quality of a requantized model against a reference model (e.g. Q4 experts vs q3 / iq2_mix experts), on held-out text.

usage: eval_quant.py EXE TEXT.txt REF.vklm CAND.vklm [CAND2.vklm ...] [--tokens N] [--windows K] [--gpu N]

For K windows of N tokens of the text it dumps the logits of every position (vkllm --logits-test) and prints, per
candidate: the mean KL divergence KL(ref || cand) of the next-token distributions, how often both pick the same best
word, and the perplexity of the real next tokens (ref and cand). Lower KL / smaller perplexity gap = closer to the
reference."""
import os, subprocess, sys, tempfile
import numpy as np

def run(exe, model, ids_path, out, gpu):
    cmd = [exe, "--config", os.path.join(os.path.dirname(out), "empty.ini"), "-m", model, "--gpu", str(gpu), "-c", "2048",
           "--logits-test", ids_path, out]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        sys.stderr.write(r.stderr[-1500:]); raise SystemExit("failed: " + " ".join(cmd))
    return r.stderr

def logsoftmax(x):
    x = x.astype(np.float64)
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))

def main():
    argv = sys.argv[1:]
    opt = {"--tokens": 384, "--windows": 3, "--gpu": 0}
    for k in list(opt):
        if k in argv:
            i = argv.index(k); opt[k] = int(argv[i + 1]); del argv[i:i + 2]
    exe, text, ref, cands = argv[0], argv[1], argv[2], argv[3:]
    tmp = tempfile.mkdtemp(); open(os.path.join(tmp, "empty.ini"), "w").close()
    toks = subprocess.run([exe, "--config", os.path.join(tmp, "empty.ini"), "-m", ref, "--tokenize-file", text], capture_output=True, text=True).stdout.split()
    ids = [int(t) for t in toks if t.lstrip("-").isdigit()]
    N, K = opt["--tokens"], opt["--windows"]
    if len(ids) < N * K:
        raise SystemExit("the text has only %d tokens" % len(ids))
    stride = (len(ids) - N) // max(1, K - 1) if K > 1 else 0
    res = {c: {"kl": [], "same": [], "nll": [], "nllref": []} for c in cands}
    for w in range(K):
        w_ids = ids[w * stride: w * stride + N]
        p = os.path.join(tmp, "ids.txt"); open(p, "w").write(" ".join(map(str, w_ids)))
        out = os.path.join(tmp, "ref.bin"); run(exe, ref, p, out, opt["--gpu"])
        lr = np.fromfile(out, np.float32).reshape(N, -1)[:-1]
        lpr = logsoftmax(lr); nxt = np.array(w_ids[1:])
        nllref = -lpr[np.arange(N - 1), nxt]
        for c in cands:
            out = os.path.join(tmp, "cand.bin"); run(exe, c, p, out, opt["--gpu"])
            lc = np.fromfile(out, np.float32).reshape(N, -1)[:-1]
            lpc = logsoftmax(lc)
            res[c]["kl"].append((np.exp(lpr) * (lpr - lpc)).sum(-1))
            res[c]["same"].append(lr.argmax(-1) == lc.argmax(-1))
            res[c]["nll"].append(-lpc[np.arange(N - 1), nxt]); res[c]["nllref"].append(nllref)
        print("  window %d/%d done" % (w + 1, K), flush=True)
    print("\n%-44s %10s %12s %12s %12s" % ("model (vs " + os.path.basename(ref) + ")", "mean KL", "same best", "perplexity", "ref ppl"))
    for c in cands:
        r = {k: np.concatenate(v) for k, v in res[c].items()}
        print("%-44s %10.4f %11.1f%% %12.2f %12.2f" % (os.path.basename(c), r["kl"].mean(), 100 * r["same"].mean(), np.exp(r["nll"].mean()), np.exp(r["nllref"].mean())))

main()
