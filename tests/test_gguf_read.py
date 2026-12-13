"""Checks tools/gguf_read.py against the official gguf package: python tests/test_gguf_read.py FILE.gguf   (needs pip install gguf)"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import gguf_read as G
import gguf

path = sys.argv[1]
g = G.GGUF(path)
ref = gguf.GGUFReader(path)
seen, bad = {}, 0
for t in ref.tensors:
    mine = g.tensors[t.name]
    assert tuple(int(x) for x in t.shape) == mine.dims, (t.name, t.shape, mine.dims)
    key = int(t.tensor_type)
    if key in seen or key not in G.BLOCK:
        continue
    seen[key] = t.name
    rows = min(3, mine.rows)
    a = g.read(t.name, 0, rows)
    raw = np.asarray(t.data).reshape(mine.rows, -1)[:rows]
    b = gguf.quants.dequantize(raw, t.tensor_type).reshape(rows, -1).astype(np.float32)
    err = float(np.abs(a - b).max())
    print("%-8s %-40s max |diff| %.3g (max |x| %.3g)" % (G.NAMES[key], t.name, err, float(np.abs(b).max())))
    bad += err > 1e-6 * max(1.0, float(np.abs(b).max()))
print("types checked:", len(seen), "- FAIL" if bad else "- OK")
sys.exit(1 if bad else 0)
