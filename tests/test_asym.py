#!/usr/bin/env python3
"""Q3 / Q2A (asymmetric 3- and 2-bit expert weights): the Python encoder, the C dequantizer, the SIMD row kernel
(AVX2, AVX-VNNI) and the plain C reference must agree.   usage: test_asym.py"""
import os, subprocess, sys, tempfile
import numpy as np
here = os.path.dirname(os.path.abspath(__file__))
root = os.path.join(here, "..")
sys.path.insert(0, os.path.join(root, "tools"))
import convert as C   # noqa: E402
import requant as RQ  # noqa: E402


def main():
    tmp = tempfile.mkdtemp()
    exe = os.path.join(tmp, "test_asym.exe" if os.name == "nt" else "test_asym")
    src = ["tests/test_asym.c", "src/kernels.c", "src/kernels_x86.c", "src/kernels_arm.c", "src/platform.c"]
    arm = getattr(os, "uname", lambda: None)() is not None and os.uname().machine == "aarch64"
    kf = ["-march=armv8.2-a+dotprod"] if arm else ["-mavx2", "-mfma", "-mf16c"]
    subprocess.run(["gcc", "-O2"] + kf + ["-Isrc"] + src + ["-lm", "-o", exe], cwd=root, check=True)
    rng = np.random.default_rng(7)
    ok = True
    for qt, bits in ((C.T_Q3, 3), (C.T_Q2A, 2)):
        rows, cols, nt = 48, 768, 5
        w = rng.standard_normal((rows, cols)).astype(np.float32) * (0.02 + 0.05 * rng.random((rows, 1)).astype(np.float32))
        w[:, ::37] *= 6   # outliers
        x = rng.standard_normal((nt, cols)).astype(np.float32)
        imp = (0.2 + rng.random(cols)).astype(np.float32)
        raw = C.encode(w, qt, imp)
        assert len(raw) == rows * C.row_bytes(qt, cols)
        py_deq = RQ.dequant(raw, qt, cols)
        rel = np.linalg.norm(py_deq - w) / np.linalg.norm(w)
        path = os.path.join(tmp, "m.bin")
        with open(path, "wb") as f:
            f.write(np.array([qt, rows, cols, nt], np.int32).tobytes()); f.write(raw); f.write(x.tobytes())
        for isa in ("avx2", ""):
            env = dict(os.environ, VKLLM_ISA=isa) if isa else dict(os.environ)
            out = os.path.join(tmp, "o.bin")
            r = subprocess.run([exe, path, out], env=env, capture_output=True, text=True)
            if r.returncode:
                print(r.stderr); return 1
            o = np.fromfile(out, np.float32)
            deq = o[:rows * cols].reshape(rows, cols); a = o[rows * cols:rows * cols + rows * nt].reshape(rows, nt); ref = o[rows * cols + rows * nt:].reshape(rows, nt)
            exact = py_deq @ x.T
            e_deq = np.abs(deq - py_deq).max()
            e_ref = np.abs(a - ref).max() / np.abs(ref).max()
            e_float = np.linalg.norm(a - exact) / np.linalg.norm(exact)
            print("   q%d, %s: encode error %.3f of the weights' norm; C dequant vs Python decode max diff %.1e; SIMD vs C reference %.1e; "
                  "SIMD vs float dot (int8 activations) %.4f  [%s]" % (bits, isa or "default", rel, e_deq, e_ref, e_float, r.stderr.strip()))
            ok &= e_deq < 1e-6 and e_ref < 2e-5 and e_float < 0.02
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


sys.exit(main())
