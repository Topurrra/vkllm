"""Gemma 4 (text path): tiny random models built with the official transformers code against the C engine, on the CPU and the GPU, plus the
converter's two RoPE tables (sliding: default, global: proportional) against transformers' own.

  python tests/test_gemma4.py VKLLM_EXE TOKENIZER.json [--work DIR] [--cpu-only]

Variants: gemma4 (E2B / E4B layout: per-layer embeddings, the last layers share the key/value cache of earlier ones, double-wide MLP, one KV head),
gemma4_u (12B / 31B layout: keys = values on the global layers, no per-layer embeddings). Both have sliding layers (window 16), global layers with
wider heads, QK / value norms, post norms, layer scalars and a final logit soft-cap. Needs torch + transformers (the tiny models and the
reference scores come from them; the reference rounds K and V to f16 like the engine's default cache). The 45-word prompt is longer than the window, so the window really cuts.
"""
import json, os, subprocess, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
exe, tokenizer = sys.argv[1:3]
work = sys.argv[sys.argv.index("--work") + 1] if "--work" in sys.argv else tempfile.mkdtemp(prefix="vkllm_gemma4_")
cpu_only = "--cpu-only" in sys.argv
os.makedirs(work, exist_ok=True)
empty = os.path.join(work, "empty.ini"); open(empty, "w").close()
bad = 0


def run(args, **kw):
    return subprocess.run(args, capture_output=True, text=True, **kw)


def compare(ref_json, out_bin, label):
    global bad
    ref = np.array(json.load(open(ref_json))["logits"], np.float32)
    out = np.fromfile(out_bin, np.float32)[: ref.size].reshape(ref.shape)
    err = np.abs(out - ref).max() / ref.std()
    same = int((out.argmax(1) == ref.argmax(1)).sum())
    ok = err < 1e-3 and same == len(ref)
    bad += not ok
    print("   %-34s error %.1e x std, same top token %d/%d  %s" % (label, err, same, len(ref), "ok" if ok else "FAIL"))


print("== RoPE tables: convert.py against transformers")
sys.path.insert(0, os.path.join(ROOT, "tools"))
import convert, torch
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding
for ghd, prop in ((512, 0.25), (256, 0.5), (128, 1.0)):
    cfg = Gemma4TextConfig(hidden_size=512, num_attention_heads=4, head_dim=256, global_head_dim=ghd, num_hidden_layers=6,
                           rope_parameters={"sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                                            "full_attention": {"rope_type": "proportional", "partial_rotary_factor": prop, "rope_theta": 1000000.0}})
    rot = Gemma4TextRotaryEmbedding(cfg)
    sl, gl = convert.gemma_rope(cfg.to_dict())
    e1 = float(np.abs(sl - rot.sliding_attention_inv_freq.numpy()).max() / np.abs(sl).max())
    e2 = float(np.abs(gl - rot.full_attention_inv_freq.numpy()).max() / np.abs(gl).max()) if len(gl) == len(rot.full_attention_inv_freq) else 1.0
    ok = e1 < 1e-6 and e2 < 1e-6
    bad += not ok
    print("   global head %d, rotated %.2f: sliding %.1e, global %.1e (nonzero %d of %d)  %s" % (ghd, prop, e1, e2, int((gl != 0).sum()), len(gl), "ok" if ok else "FAIL"))

print("== tiny random models: C engine vs the official transformers code")
for v in ("gemma4", "gemma4_u"):
    d = os.path.join(work, "tiny_" + v)
    r = run([sys.executable, os.path.join(HERE, "make_tiny_model.py"), v, d])
    if r.returncode:
        sys.exit("make_tiny_model failed:\n" + r.stderr[-800:])
    model = os.path.join(work, v + ".vklm")
    r = run([sys.executable, os.path.join(ROOT, "tools", "convert.py"), "--hf-dir", d, "--tokenizer", tokenizer, "--experts", "f32", "--dense", "f32", model])
    if r.returncode:
        sys.exit("convert failed:\n" + (r.stdout + r.stderr)[-800:])
    ids = os.path.join(work, "ids_%s.txt" % v)
    open(ids, "w").write(" ".join(map(str, json.load(open(os.path.join(d, "reference.json")))["ids"])))
    out = os.path.join(work, "out.bin")
    runs = [("0", 1), ("0", 7), ("0", 64)] + ([] if cpu_only else [("-1", 1), ("-1", 7), ("-1", 64), ("5", 7), ("4", 7)])
    for gpu, b in runs:
        r = run([exe, "--config", empty, "-m", model, "--gpu", gpu, "-b", str(b), "-t", "2", "-c", "64", "--logits-test", ids, out])
        if r.returncode:
            bad += 1
            print("   %s gpu %s batch %d: the engine failed: %s" % (v, gpu, b, r.stderr[-300:]))
            continue
        compare(os.path.join(d, "reference.json"), out, "%s, %s, batch %d" % (v, "CPU" if gpu == "0" else "GPU layers " + gpu, b))
print("FAIL" if bad else "ALL OK")
sys.exit(1 if bad else 0)
