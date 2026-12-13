"""Control vector test: random directions for a tiny model, applied with forward hooks in the official
transformers code; writes the vector file (tools/make_cvec.py's writer) and the reference logits.

  python tests/test_cvec.py TINY_DIR IDS_FILE OUT.gguf OUT.json MODE SCALE
MODE is project or add. Layer 0 gets no direction (as in the llama.cpp format), the others do.
"""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from make_cvec import write_cvec, read_cvec
from transformers import AutoConfig, AutoModelForCausalLM

tiny, ids_file, out_gguf, out_json, mode, scale = sys.argv[1:7]
scale = float(scale)
cfg = AutoConfig.from_pretrained(tiny)
model = AutoModelForCausalLM.from_pretrained(tiny, dtype=torch.float32).eval()
layers = model.model.layers if hasattr(model.model, "layers") else model.model.language_model.layers
tc = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
D = tc.hidden_size
g = np.random.default_rng(5)
# one direction on odd layers, two on even ones (the second one partly along the first)
dirs = {}
for l in range(1, len(layers)):
    d = g.standard_normal((1 + (l % 2 == 0), D)).astype(np.float32) * (1.0 if mode == "project" else 0.5)
    if len(d) == 2: d[1] += 0.6 * d[0]
    dirs[l] = d
write_cvec(out_gguf, dirs)
back = read_cvec(out_gguf)
assert sorted(back) == sorted(dirs) and all(np.array_equal(back[l], dirs[l]) for l in dirs), "writer/reader mismatch"


def hook(l):
    d = torch.tensor(dirs[l], dtype=torch.float64)
    if mode == "project": d = torch.linalg.qr(d.T)[0].T   # orthonormal basis of the directions
    d = d.float()
    def f(mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        hs = h.view(*h.shape[:-1], -1, D)          # Qwen4: the streams side by side
        if mode == "project": hs = hs - scale * (hs @ d.T) @ d
        else: hs = hs + scale * d.sum(0)
        h2 = hs.reshape(h.shape)
        return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
    return f


for l in dirs: layers[l].register_forward_hook(hook(l))
ids = torch.tensor([int(x) for x in open(ids_file).read().split()])
with torch.no_grad():
    logits = model(input_ids=ids[None]).logits[0]
json.dump({"logits": logits.tolist()}, open(out_json, "w"))
print("   reference with a control vector (%s, scale %g) on %d layers, 1-2 directions each" % (mode, scale, len(dirs)))
