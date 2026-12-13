"""Write a .vklm file with the real Qwen4-35B-A3B layer sizes but random weights and
only a few layers, to measure speed without downloading 114 GB.
usage: python make_synthetic.py OUT.vklm tokenizer.json [n_layers] [engram_rows]"""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import convert as C

out, tok = sys.argv[1], sys.argv[2]
NL = int(sys.argv[3]) if len(sys.argv) > 3 else 4
ER = int(sys.argv[4]) if len(sys.argv) > 4 else 16_000_000
D, V, E, I, HC, R = 2048, 248320, 256, 512, 4, 256
rng = np.random.default_rng(0)
cfg_vals = [D, NL, V, 16, 2, 256, 64, 16, 32, 128, 128, 4, E, 8, I, I, HC, R, 1, 2048, 3, 8, 4, 248044, 4, 128, 2048, 4, 1, 1]
lt = [1 if (l % 4) == 3 else 0 for l in range(NL)]

def qrows(qt, rows, cols, scale):
    nb = cols // 32
    rb = C.row_bytes(qt, cols)
    a = rng.integers(0, 256, size=(rows, rb), dtype=np.uint8)
    d = np.full((rows, nb), scale, np.float16).view(np.uint8).reshape(rows, -1)
    a[:, :nb * 2] = d
    if qt == C.T_Q8:
        a[:, nb * 2:] = rng.integers(-127, 128, size=(rows, cols), dtype=np.int8).view(np.uint8)
    return a.tobytes()

w = C.Writer(out, ER * C.row_bytes(C.T_Q4, 128))
w.f.seek(w.engram_off)
chunk = 1 << 20
for r in range(0, ER, chunk):
    n = min(chunk, ER - r); w.f.write(qrows(C.T_Q4, n, 128, 0.02))
def mat(name, rows, cols, qt=C.T_Q8, shape=None):
    w.add(name, qt, shape or (rows, cols), qrows(qt, rows, cols, 0.3 / np.sqrt(cols) / (127 if qt == C.T_Q8 else 7)))
def f32(name, shape, scale=0.02, base=0.0):
    w.add(name, C.T_F32, shape, (base + scale * rng.standard_normal(shape)).astype(np.float32).tobytes())
mat("embed_tokens.weight", V, D, shape=(V, D)); mat("lm_head.weight", V, D)
def hc(p, inj=True):
    f32(p + ".hc_norm.weight", (HC * D,)); mat(p + ".input_mix_weight_down.weight", R, HC * D); mat(p + ".input_mix_weight_up.weight", HC * D, R)
    if inj: f32(p + ".block_inject_weight.weight", (HC, HC * D))
hc("hyper_connection_mixer", False)
for l in range(NL):
    p = "layers.%d." % l
    hc(p + "attn_hyper_connection"); hc(p + "mlp_hyper_connection")
    if lt[l]:
        mat(p + "self_attn.q_proj.weight", 8192, D); mat(p + "self_attn.k_proj.weight", 512, D); mat(p + "self_attn.v_proj.weight", 512, D)
        mat(p + "self_attn.o_proj.weight", D, 4096); mat(p + "self_attn.indexer.index_qk_proj.weight", 640, D)
        for n, s in (("q_norm", 256), ("k_norm", 256), ("indexer.q_layernorm", 128), ("indexer.k_layernorm", 128)): f32(p + "self_attn.%s.weight" % n, (s,))
    else:
        mat(p + "linear_attn.in_proj_qkv.weight", 8192, D); mat(p + "linear_attn.in_proj_z.weight", 4096, D)
        f32(p + "linear_attn.in_proj_b.weight", (32, D)); f32(p + "linear_attn.in_proj_a.weight", (32, D))
        mat(p + "linear_attn.out_proj.weight", D, 4096); f32(p + "linear_attn.conv1d.weight", (8192, 1, 4), 0.3)
        f32(p + "linear_attn.A_log", (32,), 0.5); f32(p + "linear_attn.dt_bias", (32,), 0.5); f32(p + "linear_attn.norm.weight", (128,), 0.1, 1.0)
    f32(p + "mlp.gate.weight", (E, D)); f32(p + "mlp.shared_expert_gate.weight", (1, D))
    mat(p + "mlp.shared_expert.gate_proj.weight", I, D); mat(p + "mlp.shared_expert.up_proj.weight", I, D); mat(p + "mlp.shared_expert.down_proj.weight", D, I)
    mat(p + "mlp.experts.gate_up_proj", E * 2 * I, D, C.T_Q4, (E, 2 * I, D)); mat(p + "mlp.experts.down_proj", E * D, I, C.T_Q4, (E, D, I))
    if l == 1:
        mat(p + "ple.key_proj.weight", HC * D, 2048); mat(p + "ple.value_proj.weight", D, 2048)
        for n in ("norm_key", "norm_query", "norm_conv"): f32(p + "ple.%s.weight" % n, (HC * D,))
        f32(p + "ple.conv1d.weight", (HC * D, 1, 4))
        sizes = [ER // 16] * 16; offs = [i * (ER // 16) for i in range(16)]
        w.add(p + "ple.layer_multipliers", C.T_I64, (3,), np.array([1234567, 7654321, 99991], np.int64).tobytes())
        w.add(p + "ple.head_vocab_sizes", C.T_I64, (16,), np.array(sizes, np.int64).tobytes())
        w.add(p + "ple.head_offsets", C.T_I64, (16,), np.array(offs, np.int64).tobytes())
w.dir.append(("layers.1.ple.engram.weight", C.T_Q4, (ER, 128), w.engram_off, ER * C.row_bytes(C.T_Q4, 128)))
w.finish(cfg_vals, lt, 1e-6, 1e7, C.tokenizer_blob(tok))
print("wrote", out, os.path.getsize(out) / 1e9, "GB")
