"""Llama-style models (LlamaForCausalLM: MiniCPM5-1B / 2B, Llama 3.x, ...): tiny random models built with the official
`transformers` code against the C engine, on the CPU and on the GPU, plus the converter's RoPE tables (default / llama3 / yarn / linear)
against transformers' own.

  python tests/test_llama.py VKLLM_EXE TOKENIZER.json [--work DIR]

Run it with a Python that has torch + transformers (the tiny models and the reference scores come from them). TOKENIZER.json can be
any byte-level BPE tokenizer.json with the Llama-3 / MiniCPM5 rules (the tiny models only use ids below 512).
Variants (the engine runs with -c 45 = the prompt length: dynamic / longrope RoPE depend on it): llama (plain), llama_l3 (tied embeddings, attention and MLP biases, Llama-3 rope scaling), llama_yarn (YaRN scaling), llama_dyn (dynamic NTK scaling), llama_long (longrope), mistral_swa (sliding-window
attention).
"""
import json, math, os, subprocess, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
exe, tokenizer = sys.argv[1:3]
work = sys.argv[sys.argv.index("--work") + 1] if "--work" in sys.argv else tempfile.mkdtemp(prefix="vkllm_llama_")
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
    ok = err < 3e-3 and same == len(ref)
    bad += not ok
    print("   %-34s error %.1e x std, same top token %d/%d  %s" % (label, err, same, len(ref), "ok" if ok else "FAIL"))


print("== RoPE tables: convert.py against transformers")
sys.path.insert(0, os.path.join(ROOT, "tools"))
import convert
from transformers import LlamaConfig
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
cases = {
    "llama3": {"rope_type": "llama3", "rope_theta": 500000.0, "factor": 32.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
               "original_max_position_embeddings": 8192},
    "linear": {"rope_type": "linear", "rope_theta": 10000.0, "factor": 4.0},
    "yarn": {"rope_type": "yarn", "rope_theta": 10000.0, "factor": 4.0, "original_max_position_embeddings": 4096},
    "yarn (mscale)": {"rope_type": "yarn", "rope_theta": 1000000.0, "factor": 8.0, "original_max_position_embeddings": 4096, "attention_factor": 1.2,
                      "beta_fast": 16, "beta_slow": 2},
}
for name, rp in cases.items():
    cfg = LlamaConfig(hidden_size=512, num_attention_heads=4, head_dim=128, max_position_embeddings=32768 if "yarn" in name else 131072,
                      rope_parameters=dict(rp))
    inv, att = ROPE_INIT_FUNCTIONS[rp["rope_type"]](cfg, "cpu")
    mine = convert.rope_table(cfg.to_dict(), 128, rp["rope_theta"])
    err = float(np.abs(mine[0] / inv.numpy() - 1).max())
    mul_ok = abs(mine[1] - float(att) ** 2) < 1e-6
    ok = err < 2e-6 and mul_ok
    bad += not ok
    print("   %-16s max relative difference %.1e, score multiplier %.4f (transformers %.4f^2)  %s" % (name, err, mine[1], float(att), "ok" if ok else "FAIL"))

print("== tiny random models: C engine vs the official transformers code")
for v in ("llama", "llama_l3", "llama_yarn", "llama_dyn", "llama_long", "mistral_swa"):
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
    for gpu, b in (("0", 1), ("0", 7), ("0", 64), ("-1", 7), ("-1", 64), ("2", 7)):
        r = run([exe, "--config", empty, "-m", model, "--gpu", gpu, "-b", str(b), "-t", "2", "-c", "45", "--logits-test", ids, out])
        if r.returncode:
            bad += 1
            print("   %s gpu %s batch %d: the engine failed: %s" % (v, gpu, b, r.stderr[-300:]))
            continue
        compare(os.path.join(d, "reference.json"), out, "%s, %s, batch %d" % (v, "CPU" if gpu == "0" else "GPU layers " + gpu, b))
print("FAIL" if bad else "ALL OK")
sys.exit(1 if bad else 0)
