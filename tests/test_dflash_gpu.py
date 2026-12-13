#!/usr/bin/env python3
"""DFlash draft + GPU: the draft's block logits (and the target's logits) must agree with the CPU run.

usage: test_dflash_gpu.py EXE MODEL.vklm DRAFT [IDS.txt] [--gpu-experts N] [--gpu-device N]

Runs  EXE -m MODEL --draft-model DRAFT --logits-test IDS OUT --dflash-test DF  on the CPU (gpu_layers = 0,
draft_gpu_layers = 0), then with the model's layers on the GPU, with only the draft in GPU memory
(draft_gpu_layers = -1), and with both, and compares each run with the CPU run. The GPU does not round activations to 8 bits and the CPU does, so
the numbers are not bit-identical: the pass criteria are the same kind as --gpu-check's (error relative to the
spread of the logits, and the same best word), applied to the target's logits of every prompt position and to
the draft's logits of every position of the block. The drafted words (argmax) must match at most positions.
Exit code 0 = pass, 1 = fail, 77 = no usable GPU.
"""
import os, subprocess, sys, tempfile
import numpy as np

def run(exe, model, draft, ids, gpu, dgpu, extra, tmp, tag):
    out, df = os.path.join(tmp, tag + ".bin"), os.path.join(tmp, tag + "_df.bin")
    cmd = [exe, "--config", os.path.join(tmp, "empty.ini"), "-m", model, "--draft-model", draft, "--gpu", str(gpu),
           "--draft-gpu-layers", str(dgpu), "--logits-test", ids, out, "--dflash-test", df] + extra
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        sys.stderr.write(r.stderr[-2000:])
        raise SystemExit("run failed: " + " ".join(cmd))
    return np.fromfile(out, np.float32), np.fromfile(df, np.float32), r.stderr

def compare(name, a, b, V, avg_limit, same_frac):
    a, b = a.reshape(-1, V), b.reshape(-1, V)
    sd = a.std(axis=1) + 1e-6
    err = np.abs(a - b).mean(axis=1) / sd
    same = (a.argmax(1) == b.argmax(1)).mean()
    print("   %-26s positions %3d  mean error %.3f x std (limit %.2f)  same best word %.0f%%" % (name, len(a), err.mean(), avg_limit, 100 * same))
    return err.mean() < avg_limit and same >= same_frac

def main():
    argv = sys.argv[1:]
    extra, dev = [], []
    if "--gpu-experts" in argv:
        i = argv.index("--gpu-experts")
        extra = argv[i:i + 2]
        del argv[i:i + 2]
    if "--gpu-device" in argv:
        i = argv.index("--gpu-device")
        dev = argv[i:i + 2]
        del argv[i:i + 2]
    args = argv
    exe, model, draft = args[:3]
    with tempfile.TemporaryDirectory() as tmp:
        open(os.path.join(tmp, "empty.ini"), "w").close()
        ids = args[3] if len(args) > 3 and os.path.exists(args[3]) else os.path.join(tmp, "ids.txt")
        if not (len(args) > 3 and os.path.exists(args[3])):
            open(ids, "w").write(" ".join(str(1000 + 37 * i) for i in range(40)))
        cpu_l, cpu_d, _ = run(exe, model, draft, ids, 0, 0, [], tmp, "cpu")
        gpu_l, gpu_d, err = run(exe, model, draft, ids, -1, 0, dev + extra, tmp, "gpu")
        if "gpu:" not in err or "uploaded" not in err:
            print("no usable GPU"); return 77
        V = cpu_l.size // len(open(ids).read().split())
        ok = compare("target logits", cpu_l, gpu_l, V, 0.30, 0.8)
        ok &= compare("DFlash block logits", cpu_d, gpu_d, V, 0.30, 0.6)
        for gpu, name in ((0, "draft on GPU"), (-1, "model + draft on GPU")):
            l, d, err = run(exe, model, draft, ids, gpu, -1, dev + (extra if gpu else []), tmp, "dgpu%d" % gpu)
            if "DFlash draft (" not in err or "in GPU memory" not in err:
                sys.stderr.write(err[-2000:]); print("the DFlash draft did not go to the GPU"); return 1
            ok &= compare("target logits, " + name, cpu_l, l, V, 0.30, 0.8)
            ok &= compare("DFlash block logits, " + name, cpu_d, d, V, 0.30, 0.6)
        print("PASS" if ok else "FAIL")
        return 0 if ok else 1

sys.exit(main())
