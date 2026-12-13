"""Convert official Qwen weights (Hugging Face safetensors) into one .vklm file for the
vkllm engine. Supported: Qwen4-35B-A3B, and the smaller Qwen3.5 / Qwen3.6 models
(Qwen3.5-0.8B, -2B, -4B, -9B, -27B, -35B-A3B, Qwen3.6-27B, -35B-A3B).

Two ways to use it:

  1) Let it download for you, one shard at a time (needs only ~4 GB of extra disk):
       python convert.py --download Qwen/Qwen4-35B-A3B  qwen4-35b-a3b.vklm
       python convert.py --download Qwen/Qwen3.5-4B     qwen3.5-4b.vklm

  2) Convert a folder you already downloaded:
       python convert.py --hf-dir C:\\models\\Qwen4-35B-A3B  qwen4-35b-a3b.vklm

Precision options (default = good quality, ~32 GB):
  --experts q4|q8|f32   the 256 experts per layer (most of the model)       default q4
  --engram  q4|q8|f32   the 20B-parameter n-gram table (stays on the SSD)   default q4
  --dense   q8|q4|f32   everything else (attention, DeltaNet, embeddings)   default q8
  --vision  f16|q8|f32  the image encoder                                   default f16
  --no-vision           leave out the image encoder
  --no-mtp              leave out the multi-token-prediction layer
  --mtp-from SRC        take the multi-token-prediction layer from another copy of the model
                        (a Hugging Face repo or a folder), see below
  --draft-model SRC     also convert a DFlash draft model (a Hugging Face repo or a folder)
                        into its own small file: <output>.draft. Without --download/--hf-dir
                        only the draft is converted, into <output> itself. Example:
                          convert.py qwen3.5-4b.dflash --draft-model z-lab/Qwen3.5-4B-DFlash
  --draft-prec q8|q4|f32  draft weight precision (norms stay f32)            default q8

Modified models (for example made with Heretic) are usually saved with the transformers library,
which drops the multi-token-prediction layer, so "fast writing" would be off. Take that layer
from the original model; only its ~0.2-1.6 GB is downloaded:
       python convert.py --download someone/Qwen3.5-4B-heretic qwen3.5-4b-heretic.vklm --mtp-from Qwen/Qwen3.5-4B

JEV decision models (autotrust/JEV-9B, ...): a folder with head.safetensors + judge_config.json is detected
automatically (--jev auto|on|off). The System 1 LoRA in adapter/ is merged into the weights while converting
(the shipped backbone is the untouched base model; decisions need backbone + adapter), and the 24-slot decision head,
slot layout and per-kind temperatures (calibration.json) are stored as extra "jev.*" tensors that older engines ignore:
       python convert.py --hf-dir C:\\models\\JEV-9B --dense q4 jev-9b-q4.vklm
Run it with: vkllm -m jev-9b-q4.vklm --decide questions.json

Only needs: numpy (and huggingface_hub for --download and --mtp-from with a repo).
"""
import argparse, concurrent.futures as cf, json, math, os, re, struct, sys, time
import numpy as np

T_F32, T_Q8, T_Q4, T_I64, T_F16 = 0, 1, 2, 3, 4
T_Q3, T_Q2A = 6, 7   # routed experts only: asymmetric 3 / 2-bit blocks (see src/kernels.h)
QB = 32
CFG_N = 64
HEADER_FMT = "<8sII3Q64i2f256s"
VERSION = 2
DIR_FMT = "<96sII4QQQ"
ENGRAM_ALIGN = 4096
POOL = cf.ThreadPoolExecutor(max(1, min(16, os.cpu_count() or 1)))

# ----------------------------------------------------------------------------- safetensors
DTYPES = {"BF16": (np.uint16, 2), "F16": (np.float16, 2), "F32": (np.float32, 4), "I64": (np.int64, 8)}


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h, 8 + n


def load_tensor(path, base, info, rows=None):
    """Returns the tensor as float32 (or int64). rows=(r0, r1) loads a slice of the first axis."""
    dt, size = DTYPES[info["dtype"]]
    shape = list(info["shape"])
    start, end = info["data_offsets"]
    row_elems = int(np.prod(shape[1:])) if len(shape) > 1 else 1
    if rows is not None:
        start += rows[0] * row_elems * size
        end = start + (rows[1] - rows[0]) * row_elems * size
        shape[0] = rows[1] - rows[0]
    mm = np.memmap(path, dtype=np.uint8, mode="r", offset=base + start, shape=(end - start,))
    a = np.frombuffer(mm, dtype=dt).reshape(shape)
    if info["dtype"] == "BF16":
        return (a.astype(np.uint32) << 16).view(np.float32)
    if info["dtype"] == "I64":
        return np.array(a)
    return a.astype(np.float32)


# ----------------------------------------------------------------------------- quantization
def quant_q8(x):
    rows, cols = x.shape
    b = x.reshape(rows, cols // QB, QB)
    d = (np.abs(b).max(-1) / 127.0).astype(np.float16)
    df = d.astype(np.float32)[..., None]
    q = np.clip(np.rint(np.divide(b, df, out=np.zeros_like(b), where=df > 0)), -127, 127).astype(np.int8)
    return np.concatenate([d.view(np.uint8).reshape(rows, -1), q.reshape(rows, cols).view(np.uint8)], axis=1)


def quant_q4(x):
    """4-bit blocks of 32 with one fp16 scale. Tries a few scales per block and keeps the
    one with the smallest squared error."""
    rows, cols = x.shape
    b = x.reshape(rows, cols // QB, QB)
    idx = np.abs(b).argmax(-1)[..., None]
    mx = np.take_along_axis(b, idx, -1)  # signed value with the largest magnitude
    best_q, best_d, best_e = None, None, None
    for c in (-8.0, -7.5, -7.0, -6.5):
        d = (mx / c).astype(np.float16).astype(np.float32)
        q = np.clip(np.rint(np.divide(b, d, out=np.zeros_like(b), where=d != 0)), -8, 7)
        e = ((q * d - b) ** 2).sum(-1, keepdims=True)
        if best_q is None:
            best_q, best_d, best_e = q, d, e
        else:
            better = e < best_e
            best_q = np.where(better, q, best_q); best_d = np.where(better, d, best_d); best_e = np.minimum(e, best_e)
    q = (best_q + 8).astype(np.uint8)
    packed = (q[..., :16] | (q[..., 16:] << 4)).reshape(rows, cols // 2)
    d16 = best_d[..., 0].astype(np.float16)
    return np.concatenate([d16.view(np.uint8).reshape(rows, -1), packed], axis=1)


def quant_asym(x, bits, imp=None):
    """Asymmetric blocks of 32 (value = d*q - m, q = 0..2^bits-1) with 8-bit block scales and minimums (one fp16
    scale each per row); 3.5 bits per weight for 3 bits, 2.5 for 2. Per block the (min, max) range is chosen by a small
    search plus a weighted least-squares refinement; imp (one importance per column, e.g. the mean squared input from
    vkllm --imatrix-out) weights the squared error. Layout: see src/kernels.h. cols must be a multiple of 256."""
    L = (1 << bits) - 1
    rows, cols = x.shape
    nb = cols // QB
    if cols % 256:
        raise ValueError("Q3/Q2 need a width that is a multiple of 256")
    b = np.ascontiguousarray(x, dtype=np.float32).reshape(rows, nb, QB)
    wgt = np.ones((1, nb, QB), np.float32) if imp is None else np.asarray(imp, np.float32).reshape(1, nb, QB)
    bmin = np.minimum(b.min(-1), 0.0)
    bmax = np.maximum(b.max(-1), 0.0)

    def codes(lo, d):
        return np.clip(np.rint((b - lo[..., None]) / d[..., None]), 0, L)

    def err(q, lo, d):
        return (wgt * (q * d[..., None] + lo[..., None] - b) ** 2).sum(-1)
    best = None
    for a, c in ((1.0, 1.0), (0.92, 0.92), (0.84, 0.84), (1.0, 0.9), (0.9, 1.0), (0.76, 0.76)):
        lo, hi = bmin * a, bmax * c
        d = np.maximum((hi - lo) / L, 1e-12)
        e = err(codes(lo, d), lo, d)
        if best is None:
            best = [lo, d, e]
        else:
            m = e < best[2]
            best = [np.where(m, lo, best[0]), np.where(m, d, best[1]), np.minimum(e, best[2])]
    lo, d, e = best
    q = codes(lo, d)
    sw = wgt.sum(-1); swq = (wgt * q).sum(-1); swqq = (wgt * q * q).sum(-1)
    swx = (wgt * b).sum(-1); swqx = (wgt * q * b).sum(-1)
    det = sw * swqq - swq * swq
    ok = det > 1e-9 * np.maximum(sw * swqq, 1e-30)
    dd = np.where(ok, det, 1.0)
    d2 = np.maximum(np.where(ok, (sw * swqx - swq * swx) / dd, d), 1e-12)
    lo2 = np.minimum(np.where(ok, (swqq * swx - swq * swqx) / dd, lo), 0.0)
    e2 = err(codes(lo2, d2), lo2, d2)
    m = e2 < e
    lo = np.where(m, lo2, lo); d = np.where(m, d2, d)
    # 8-bit scales and minimums, relative to the row's largest
    dsc = (d.max(-1, keepdims=True) / 255.0).astype(np.float16)
    dmn = ((-lo).max(-1, keepdims=True) / 255.0).astype(np.float16)
    dsc32, dmn32 = dsc.astype(np.float32), dmn.astype(np.float32)
    sc8 = np.clip(np.rint(np.divide(d, dsc32, out=np.zeros_like(d), where=dsc32 > 0)), 0, 255)
    sc8 = np.where((d > 1e-11) & (sc8 < 1), 1, sc8)
    mn8 = np.clip(np.rint(np.divide(-lo, dmn32, out=np.zeros_like(d), where=dmn32 > 0)), 0, 255)
    dq, mq = dsc32 * sc8, dmn32 * mn8
    q = np.clip(np.rint(np.divide(b + mq[..., None], dq[..., None], out=np.zeros_like(b), where=dq[..., None] > 0)), 0, L).astype(np.uint8)
    # pack groups of 8 blocks: vector v holds, for block k, weights 16*(v&1)+4*(v>>1)+s (s = 0..3) at byte 4k+s
    qg = q.reshape(rows, nb // 8, 8, QB)
    vec = [qg[..., 16 * (v & 1) + 4 * (v >> 1): 16 * (v & 1) + 4 * (v >> 1) + 4].reshape(rows, nb // 8, 32) for v in range(8)]
    g = [sum((vec[2 * i + h] & 3) << (2 * i) for i in range(4)).astype(np.uint8) for h in range(2)]
    parts = [g[0], g[1]]
    if bits == 3:
        parts.append(sum(((vec[v] >> 2) & 1) << v for v in range(8)).astype(np.uint8))
    data = np.concatenate(parts, axis=-1).reshape(rows, -1)
    head = np.concatenate([dsc, dmn], axis=1).view(np.uint8).reshape(rows, 4)
    return np.concatenate([head, sc8.astype(np.uint8), mn8.astype(np.uint8), data], axis=1)


def encode(x, qtype, imp=None):
    """x: float32 2D. Returns bytes of the rows in the engine's format."""
    if qtype in (T_Q3, T_Q2A):
        step = max(1, (1 << 21) // x.shape[1])
        bits = 3 if qtype == T_Q3 else 2
        parts = list(POOL.map(lambda r: quant_asym(x[r:r + step], bits, imp), range(0, x.shape[0], step)))
        return b"".join(p.tobytes() for p in parts)
    if qtype == T_F32:
        return np.ascontiguousarray(x, dtype=np.float32).tobytes()
    if qtype == T_F16:
        return np.ascontiguousarray(x, dtype=np.float16).tobytes()
    fn = quant_q8 if qtype == T_Q8 else quant_q4
    step = max(1, (1 << 22) // x.shape[1])  # ~4M values per work item
    parts = list(POOL.map(lambda r: fn(np.ascontiguousarray(x[r:r + step])), range(0, x.shape[0], step)))
    return b"".join(p.tobytes() for p in parts)


def row_bytes(qtype, cols):
    nb = cols // QB
    return {T_F32: cols * 4, T_Q8: nb * 2 + cols, T_Q4: nb * 2 + cols // 2, T_I64: cols * 8, T_F16: cols * 2,
            T_Q3: 4 + nb * 2 + nb // 8 * 96, T_Q2A: 4 + nb * 2 + nb // 8 * 64}[qtype]


# ----------------------------------------------------------------------------- config
def is_prime(v):
    if v < 2: return False
    if v % 2 == 0: return v == 2
    for d in range(3, math.isqrt(v) + 1, 2):
        if v % d == 0: return False
    return True


def engram_rows(t, ple_index=0):
    heads = (t["ngram_size"] - 1) * t["heads_per_ngram"]
    total = 0
    p = t["ngram_vocab_size_base"] - 1
    # head i of PLE layer k uses the (k*heads + i + 1)-th prime >= base
    for _ in range(ple_index * heads):
        p += 1
        while not is_prime(p): p += 1
    for _ in range(heads):
        p += 1
        while not is_prime(p): p += 1
        total += p
    div = t.get("make_ngram_vocab_size_divisible_by", 128)
    return (total + div - 1) // div * div


def build_cfg(cfg):
    t = cfg.get("text_config", cfg)
    g = lambda k, d=0: t.get(k, d) if t.get(k) is not None else d
    rp = t.get("rope_parameters") or {}
    prf = rp.get("partial_rotary_factor", t.get("partial_rotary_factor", 1.0))
    ple_ids = t.get("ple_layer_ids") or []
    if len(ple_ids) > 1:
        sys.exit("only one PLE layer is supported")
    eos = t.get("eos_token_id")
    eos = eos[0] if isinstance(eos, list) else eos
    gate = t.get("output_gate_type") or "silu"
    experts = g("num_experts") or g("n_routed_experts")
    mt0 = cfg.get("model_type", "") + t.get("model_type", "")
    minicpm = "minicpm5" in mt0
    if minicpm and (g("n_group", 1) != 1 or g("topk_group", 1) != 1):
        sys.exit("MiniCPM5 with expert groups is not supported")
    sec = rp.get("mrope_section") or [0, 0, 0]
    if rp.get("mrope_interleaved") is False and any(sec):
        sys.exit("non-interleaved multimodal RoPE is not supported")
    mt = cfg.get("model_type", "") + t.get("model_type", "")
    vc = cfg.get("vision_config") or {}
    vrp = vc.get("rope_parameters") or {}
    vals = [
        t["hidden_size"], t["num_hidden_layers"], t["vocab_size"], t["num_attention_heads"], t["num_key_value_heads"],
        t["head_dim"], int(t["head_dim"] * prf),
        g("linear_num_key_heads"), g("linear_num_value_heads"), g("linear_key_head_dim"), g("linear_value_head_dim"),
        g("linear_conv_kernel_dim"),
        experts, g("num_experts_per_tok") if experts else 0, g("moe_intermediate_size") if experts else 0,
        (g("shared_expert_intermediate_size") or g("n_shared_experts") * g("moe_intermediate_size")) if experts else 0,
        g("hc_count", 1), g("hc_lowrank"),
        (ple_ids[0] - 1) if ple_ids else -1, (g("ple_embed_dim") or t["hidden_size"]) if ple_ids else 0, g("ngram_size", 3),
        g("heads_per_ngram", 8), g("ple_conv_kernel_size", 4), eos if eos is not None else 0,
        g("indexer_n_heads"), g("indexer_head_dim"), g("indexer_budget"), g("indexer_compress_ratio"),
        1 if gate == "sigmoid" else 0, 1 if t.get("norm_topk_prob", True) else 0,
        g("intermediate_size") if (minicpm or not experts) else 0,   # MiniCPM5: its first layer is dense
        sec[0], sec[1], sec[2],
        0,                                      # MTP layers: filled in when the tensors are found
        2 if minicpm else 0 if "qwen4" in mt else 1,
        cfg.get("image_token_id") or 0, cfg.get("vision_start_token_id") or 0, cfg.get("vision_end_token_id") or 0,
        0, vc.get("hidden_size", 0), vc.get("num_heads", 0), vc.get("intermediate_size", 0), vc.get("patch_size", 0),
        vc.get("temporal_patch_size", 0), vc.get("spatial_merge_size", 0), vc.get("num_position_embeddings", 0),
        vc.get("out_hidden_size", 0), int(vrp.get("rope_theta", vc.get("rope_theta", 10000))),
    ]
    vals[39] = vc.get("depth", 0)   # vision depth (cleared later if the encoder is left out)
    vals.append(0)                  # 49: thinking default, from the chat template (set in main)
    vals.append(1 if minicpm else 0)                                          # 50: sigmoid expert scores + bias
    vals.append(int(round(t.get("routed_scaling_factor", 1.0) * 10000)) if minicpm else 0)   # 51: expert weight scale
    if vc and vc.get("hidden_act", "gelu_pytorch_tanh") != "gelu_pytorch_tanh":
        sys.exit("unsupported vision activation " + vc.get("hidden_act"))
    lt = [1 if x in ("full_attention", "indexed_attention") else 0
          for x in (t.get("layer_types") or ["full_attention"] * t["num_hidden_layers"])]
    return t, vals, lt, float(t.get("rms_norm_eps", 1e-6)), float(rp.get("rope_theta", t.get("rope_theta", 1e7)))


# ----------------------------------------------------------------------------- tokenizer
def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, map(chr, cs)))


def tokenizer_blob(path):
    tj = json.load(open(path, encoding="utf-8"))
    dec = {v: k for k, v in bytes_to_unicode().items()}
    vocab = tj["model"]["vocab"]
    added = tj.get("added_tokens", [])
    n = max(max(vocab.values()), max([a["id"] for a in added] or [0])) + 1
    toks = [b""] * n
    for s, i in vocab.items():
        toks[i] = bytes(dec[c] for c in s)
    special = []
    for a in added:
        toks[a["id"]] = a["content"].encode("utf-8")
        if a.get("special", True):
            special.append(a["id"])
    out = [struct.pack("<I", n)]
    for b in toks:
        out.append(struct.pack("<H", len(b)) + b)
    merges = tj["model"]["merges"]
    pairs = []
    for mg in merges:
        a, b = mg.split(" ", 1) if isinstance(mg, str) else mg
        pairs.append(struct.pack("<II", vocab[a], vocab[b]))
    out.append(struct.pack("<I", len(pairs)))
    out += pairs
    out.append(struct.pack("<I", len(special)))
    out += [struct.pack("<I", i) for i in special]
    norm = tj.get("normalizer") or {}
    nfc = norm.get("type") == "NFC" or any(x.get("type") == "NFC" for x in norm.get("normalizers", []))
    # MiniCPM5: numbers are first cut into groups of up to 3 digits, and letters do not take marks
    pre = json.dumps(tj.get("pre_tokenizer") or {})
    digits3 = "\\p{N}{1,3}" in pre
    flags = (1 if tj["model"].get("ignore_merges") else 0) | (2 if nfc else 0) | (4 if digits3 else 0)
    out.append(struct.pack("<I", flags))
    return b"".join(out)


# ----------------------------------------------------------------------------- conversion
F32_KEYS = ("mlp.gate.weight", "shared_expert_gate", "block_inject_weight", "in_proj_a", "in_proj_b", "pos_embed")


class Writer:
    def __init__(self, path, n_engram_bytes):
        self.f = open(path, "wb")
        self.f.write(b"\0" * ENGRAM_ALIGN)
        self.engram_off = ENGRAM_ALIGN
        self.end = ENGRAM_ALIGN + (n_engram_bytes + ENGRAM_ALIGN - 1) // ENGRAM_ALIGN * ENGRAM_ALIGN
        self.f.truncate(self.end)
        self.dir = []

    def add(self, name, qtype, shape, data):
        self.end = (self.end + 63) // 64 * 64
        self.f.seek(self.end)
        self.f.write(data)
        self.dir.append((name, qtype, shape, self.end, len(data)))
        self.end += len(data)

    def write_engram_rows(self, row0, rb, data):
        self.f.seek(self.engram_off + row0 * rb)
        self.f.write(data)

    def finish(self, vals, lt, eps, theta, tok, magic=b"VKLLM001"):
        self.end = (self.end + 63) // 64 * 64
        tok_off = self.end
        self.f.seek(tok_off); self.f.write(tok)
        dir_off = (tok_off + len(tok) + 63) // 64 * 64
        self.f.seek(dir_off)
        for name, qt, shape, off, nb in self.dir:
            shp = list(shape) + [0] * (4 - len(shape))
            self.f.write(struct.pack(DIR_FMT, name.encode()[:95], qt, len(shape), *shp, off, nb))
        cfg = vals + [0] * (CFG_N - len(vals))
        hdr = struct.pack(HEADER_FMT, magic, VERSION, len(self.dir), dir_off, tok_off, len(tok), *cfg, eps, theta,
                          bytes(lt + [0] * (256 - len(lt))))
        self.f.seek(0); self.f.write(hdr)
        self.f.close()


def normalize(name):
    if name.startswith("model.visual."):
        return name[len("model."):]
    if name.startswith("model.mtp."):
        return name[len("model."):]
    for p in ("model.language_model.", "model."):
        if name.startswith(p):
            return name[len(p):]
    return name


class Converter:
    def __init__(self, args, cfg, tok_path):
        self.args = args
        self.t, self.vals, self.lt, self.eps, self.theta = build_cfg(cfg)
        t = self.t
        self.ple_layer = self.vals[18]
        self.engram_q = {"q4": T_Q4, "q8": T_Q8, "f32": T_F32}[args.engram]
        if self.ple_layer >= 0:
            self.e_rows = engram_rows(t)
            self.e_dim = self.vals[19] // ((t.get("ngram_size", 3) - 1) * t.get("heads_per_ngram", 8))
            self.e_rb = row_bytes(self.engram_q, self.e_dim)
            n_eb = self.e_rows * self.e_rb
        else:
            self.e_rows = 0; n_eb = 0
        self.w = Writer(args.out, n_eb)
        self.engram_done = 0
        self.tok = tokenizer_blob(tok_path)
        self.pending = {}  # per-expert tensors waiting to be fused (layer -> dict)
        self.seen = set()
        self.has_vision = self.has_mtp = False
        self.tied = bool(cfg.get("tie_word_embeddings", self.t.get("tie_word_embeddings", False)))
        self.jev = None                      # JEV decision head (see load_jev)
        self.lora = {}; self.lora_scale = 0.0; self.lora_used = set()

    def load_jev(self, d, merge=True):
        """JEV (System 1) folder: decision head + judge_config + calibration, and the LoRA adapter to merge."""
        jc = json.load(open(os.path.join(d, "judge_config.json"), encoding="utf-8"))
        hdr, base = read_header(os.path.join(d, "head.safetensors"))
        if "proj.weight" not in hdr:
            sys.exit("error: head.safetensors has no proj.weight")
        W = load_tensor(os.path.join(d, "head.safetensors"), base, hdr["proj.weight"])
        b = load_tensor(os.path.join(d, "head.safetensors"), base, hdr["proj.bias"]) if "proj.bias" in hdr else np.zeros(W.shape[0], np.float32)
        slots = jc["slots"]
        ns = int(slots["num_slots"])
        if W.shape != (ns, self.t["hidden_size"]) or b.shape != (ns,):
            sys.exit("error: decision head shape %s does not fit hidden size %d / %d slots" % (W.shape, self.t["hidden_size"], ns))
        if slots.get("template_version", "bare-v1") != "bare-v1":
            sys.exit("error: unsupported JEV prompt template %r (the engine implements bare-v1)" % slots.get("template_version"))
        rg = slots["ranges"]
        order = ("noul", "score", "choice")     # engine kind numbers 0, 1, 2
        if any(k not in rg for k in order):
            sys.exit("error: judge_config.json has no slot ranges for noul / score / choice")
        cal = {}
        cp = os.path.join(d, "calibration.json")
        if os.path.exists(cp):
            cal = json.load(open(cp, encoding="utf-8")).get("per_kind", {})
        else:
            print("warning: no calibration.json, using temperature 1.0 for every kind")
        self.jev = dict(W=W.astype(np.float32), b=b.astype(np.float32), n=ns,
                        ranges=np.array([rg[k] for k in order], np.int64),
                        temp=np.array([float(cal.get(k, 1.0)) for k in order], np.float32),
                        ids=np.array(jc.get("verbalizer_ids", [0] * ns), np.int64),
                        softcap=float(jc.get("softcap") or 0.0))
        print("JEV decision head: %d slots, temperatures noul %.4f / score %.4f / choice %.4f, softcap %s"
              % (ns, *self.jev["temp"], self.jev["softcap"] or "none"))
        ap = os.path.join(d, jc.get("adapter_subfolder", "adapter"), "adapter_model.safetensors")
        if jc.get("weights_mode") == "unmerged" and not (merge and os.path.exists(ap)):
            sys.exit("error: this JEV model keeps its System 1 LoRA separate (weights_mode=unmerged), and decisions need it: "
                     "%s is missing. The engine reads the merged weights." % ap)
        if jc.get("weights_mode") == "unmerged" and merge:
            acfg = json.load(open(os.path.join(os.path.dirname(ap), "adapter_config.json"), encoding="utf-8"))
            if acfg.get("use_dora") or acfg.get("use_rslora"):
                sys.exit("error: DoRA / rsLoRA adapters are not supported")
            self.lora_scale = float(acfg["lora_alpha"]) / float(acfg["r"])
            h, b0 = read_header(ap)
            pairs = {}
            for k, info in h.items():
                m = re.match(r"(?:base_model\.model\.)?(.*)\.lora_([AB])\.weight$", k)
                if not m:
                    sys.exit("error: unexpected adapter tensor " + k)
                pairs.setdefault(normalize(m.group(1)) + ".weight", {})[m.group(2)] = load_tensor(ap, b0, info)
            self.lora = {n: (v["A"], v["B"]) for n, v in pairs.items()}
            print("LoRA adapter: %d modules, r=%d, alpha=%g (scale %g), merged while converting"
                  % (len(self.lora), acfg["r"], acfg["lora_alpha"], self.lora_scale))

    def qtype_for(self, name, shape, is_int=False):
        if is_int:
            return T_I64
        if len(shape) == 1 or name.endswith("conv1d.weight") or any(k in name for k in F32_KEYS):
            return T_F32
        if name.startswith("visual."):
            q = self.args.vision
        elif ".mlp.experts." in name:
            q = self.args.experts
        else:
            q = self.args.dense
        qt = {"q4": T_Q4, "q8": T_Q8, "f32": T_F32, "f16": T_F16}[q]
        if shape[-1] % QB and qt != T_F16:
            qt = T_F32
        return qt

    def emit(self, name, arr):
        qt = self.qtype_for(name, arr.shape, arr.dtype == np.int64)
        if qt == T_I64:
            self.w.add(name, T_I64, arr.shape, np.ascontiguousarray(arr, dtype=np.int64).tobytes())
        else:
            x2 = arr.reshape(-1, arr.shape[-1]).astype(np.float32, copy=False)
            self.w.add(name, qt, arr.shape, encode(x2, qt))
        self.seen.add(name)

    def emit_sliced(self, name, arr):
        """Like emit, but encodes a big array a few rows at a time (the 4-bit encoder needs several
        temporary copies of what it encodes; all experts of a layer at once can exceed the RAM)."""
        qt = self.qtype_for(name, arr.shape)
        x2 = arr.reshape(-1, arr.shape[-1])
        step = max(1, (1 << 24) // x2.shape[1])
        f32 = lambda a: (a.astype(np.uint32) << 16).view(np.float32) if a.dtype == np.uint16 else a.astype(np.float32, copy=False)
        self.w.add(name, qt, arr.shape, b"".join(encode(f32(x2[r:r + step]), qt) for r in range(0, x2.shape[0], step)))
        self.seen.add(name)

    def skip(self, name):
        if name.startswith("visual."):
            return self.args.no_vision or not self.vals[39]
        if name.startswith("mtp."):
            return self.args.no_mtp
        return False

    def handle(self, path, base, raw, info):
        name = normalize(raw)
        if self.skip(name):
            return
        if name.startswith("visual."):
            self.has_vision = True
        if name.startswith("mtp."):
            self.has_mtp = True
        # Engram table (possibly split into shards)
        m = re.match(r"layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.(?:shard_(\d+)\.)?weight$", name)
        if m:
            shard = int(m.group(2)) if m.group(2) else 0
            rows, cols = info["shape"]
            row0 = shard * rows
            assert cols == self.e_dim, "unexpected n-gram embedding width"
            assert row0 + rows <= self.e_rows, "n-gram table larger than the config says"
            step = 1 << 17
            for r in range(0, rows, step):
                r1 = min(rows, r + step)
                x = load_tensor(path, base, info, (r, r1))
                self.w.write_engram_rows(row0 + r, self.e_rb, encode(x, self.engram_q))
            self.engram_done += rows
            return
        name = name.replace("mlp.shared_experts.", "mlp.shared_expert.")   # MiniCPM5
        name = name.replace("ple.ple_embedding.layer_multipliers", "ple.layer_multipliers")
        name = name.replace("ple.ple_embedding.ngram_heads_vocab_sizes", "ple.head_vocab_sizes")
        name = name.replace("ple.ple_embedding.ngram_heads_offsets", "ple.head_offsets")
        # per-expert layout (as written by save_pretrained) -> fused like the official checkpoint
        m = re.match(r"((?:mtp\.)?layers\.\d+\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$", name)
        if m:
            key, e, part = m.group(1), int(m.group(2)), m.group(3)
            d = self.pending.setdefault(key, {})
            if info["dtype"] == "BF16":   # kept as the original 2-byte numbers until encoded (half the RAM)
                d[(e, part)] = (load_tensor(path, base, info).view(np.uint32) >> 16).astype(np.uint16)
            else:
                d[(e, part)] = load_tensor(path, base, info)
            E = self.vals[12]
            if len(d) == 3 * E:
                gu = np.stack([np.concatenate([d[(i, "gate_proj")], d[(i, "up_proj")]], 0) for i in range(E)])
                dn = np.stack([d[(i, "down_proj")] for i in range(E)])
                del self.pending[key], d   # free the per-expert copies before encoding
                self.emit_sliced(key + ".gate_up_proj", gu)
                self.emit_sliced(key + ".down_proj", dn)
            return
        shape = info["shape"]
        if len(shape) >= 2 and shape[0] > 4096 and int(np.prod(shape)) > (1 << 26):
            # big tensor: convert in slices of the first axis to keep memory low
            qt = self.qtype_for(name, shape)
            step = max(1, (1 << 26) // int(np.prod(shape[1:])))
            chunks = []
            for r in range(0, shape[0], step):
                x = load_tensor(path, base, info, (r, min(shape[0], r + step)))
                chunks.append(encode(x.reshape(-1, shape[-1]), qt))
            self.w.add(name, qt, shape, b"".join(chunks))
            self.seen.add(name)
            return
        x = load_tensor(path, base, info)
        if name in self.lora:   # W + alpha/r * B A  (what peft's merge_and_unload does)
            A, B = self.lora[name]
            if x.shape != (B.shape[0], A.shape[1]):
                sys.exit("error: LoRA shape %s x %s does not fit %s %s" % (B.shape, A.shape, name, x.shape))
            x = x + np.float32(self.lora_scale) * (B @ A)
            self.lora_used.add(name)
        if self.vals[35] == 2 and (name.endswith("layernorm.weight") or name == "norm.weight"):
            x = x - 1.0   # MiniCPM5 norms multiply by w; the engine multiplies by 1 + w (Qwen)
        if x.ndim > 2 and name.startswith("visual."):
            # the patch embedding is a Conv3d with stride = kernel: really a matrix over
            # the flattened (channel, time, row, column) patch
            x = x.reshape(x.shape[0], -1)
        self.emit(name, x)

    def process_file(self, path):
        h, base = read_header(path)
        # by layer and expert number, so that each layer's experts are complete (and freed) before the
        # next layer's arrive; in file order they can be interleaved across layers and fill the RAM
        key = lambda kv: [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", kv[0])]
        for raw, info in sorted(h.items(), key=key):
            if raw != "__metadata__":
                self.handle(path, base, raw, info)

    def finish(self):
        if self.pending:
            sys.exit("error: incomplete expert tensors: %s" % list(self.pending))
        if set(self.lora) - self.lora_used:
            sys.exit("error: %d LoRA modules matched no weight, e.g. %s" % (len(set(self.lora) - self.lora_used), sorted(set(self.lora) - self.lora_used)[:3]))
        if self.jev:
            j = self.jev
            self.w.add("jev.proj.weight", T_F32, j["W"].shape, np.ascontiguousarray(j["W"]).tobytes())
            self.w.add("jev.proj.bias", T_F32, j["b"].shape, np.ascontiguousarray(j["b"]).tobytes())
            self.w.add("jev.temperature", T_F32, j["temp"].shape, j["temp"].tobytes())   # noul, score, choice
            self.w.add("jev.slot_ranges", T_I64, j["ranges"].shape, j["ranges"].tobytes())   # [first, end) slot per kind
            self.w.add("jev.verbalizer_ids", T_I64, j["ids"].shape, j["ids"].tobytes())
            while len(self.vals) < 55:
                self.vals.append(0)
            self.vals[52] = j["n"]; self.vals[53] = 1; self.vals[54] = int(round(j["softcap"] * 10000))   # C_JEV_*
        if "lm_head.weight" not in self.seen and not self.tied:
            sys.exit("error: lm_head.weight not found")
        if "embed_tokens.weight" not in self.seen:
            sys.exit("error: embed_tokens.weight not found")
        self.vals[34] = 1 if self.has_mtp and "mtp.pre_fc_norm_embedding.weight" in self.seen else 0
        if not self.has_vision:
            self.vals[39] = 0
        if self.ple_layer >= 0 and self.engram_done != self.e_rows:
            print("warning: n-gram table rows written %d of %d" % (self.engram_done, self.e_rows))
        if self.ple_layer >= 0:
            self.w.dir.append(("layers.%d.ple.engram.weight" % self.ple_layer, self.engram_q, (self.e_rows, self.e_dim),
                               self.w.engram_off, self.e_rows * self.e_rb))
        self.w.finish(self.vals, self.lt, self.eps, self.theta, self.tok)


# ----------------------------------------------------------------------------- --mtp-from
def is_mtp(raw):
    return normalize(raw).startswith("mtp.")


def http_range(url, start, end):
    """Bytes [start, end) of a file on Hugging Face."""
    import urllib.request
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"Range": "bytes=%d-%d" % (start, end - 1)})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if len(data) != end - start:
                raise IOError("got %d bytes instead of %d" % (len(data), end - start))
            return data
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def mtp_tensors(src, tmp_dir):
    """Copies the MTP layer's tensors from another copy of the model (a folder or a Hugging Face
    repo) into one small .safetensors file. From a repo only those bytes are downloaded."""
    pieces = []   # (raw name, info, reader, start, end); reader(start, end) -> bytes
    if os.path.isdir(src):
        for fn in sorted(f for f in os.listdir(src) if f.endswith(".safetensors")):
            p = os.path.join(src, fn)
            h, base = read_header(p)
            def rd(a, b, p=p):
                with open(p, "rb") as f:
                    f.seek(a)
                    return f.read(b - a)
            pieces += [(raw, info, rd, base + info["data_offsets"][0], base + info["data_offsets"][1])
                       for raw, info in h.items() if is_mtp(raw)]
    else:
        from huggingface_hub import hf_hub_download, hf_hub_url
        try:
            idx = json.load(open(hf_hub_download(src, "model.safetensors.index.json", local_dir=tmp_dir), encoding="utf-8"))
            files = sorted({fn for raw, fn in idx["weight_map"].items() if is_mtp(raw)})
        except Exception:   # small models come as one file without an index
            files = ["model.safetensors"]
        for fn in files:
            url = hf_hub_url(src, fn)
            n = struct.unpack("<Q", http_range(url, 0, 8))[0]
            h = json.loads(http_range(url, 8, 8 + n))
            h.pop("__metadata__", None)
            rd = lambda a, b, url=url: http_range(url, a, b)
            pieces += [(raw, info, rd, 8 + n + info["data_offsets"][0], 8 + n + info["data_offsets"][1])
                       for raw, info in h.items() if is_mtp(raw)]
    if not pieces:
        sys.exit("error: %s has no multi-token-prediction layer (no mtp.* tensors)" % src)
    hdr, off = {}, 0
    for raw, info, _, a, b in pieces:
        hdr[raw] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [off, off + b - a]}
        off += b - a
    hb = json.dumps(hdr).encode()
    hb += b" " * (-len(hb) % 8)
    os.makedirs(tmp_dir, exist_ok=True)
    out = os.path.join(tmp_dir, "mtp_only.safetensors")
    with open(out, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for raw, info, rd, a, b in pieces:   # in pieces of up to 64 MB
            for c in range(a, b, 64 << 20):
                f.write(rd(c, min(b, c + (64 << 20))))
    return out, off


def add_mtp(conv, args):
    """--mtp-from: the MTP layer from the original model when the converted one has none."""
    if args.no_mtp or conv.vals[35] == 2:   # MiniCPM5 has no such layer
        return
    if conv.has_mtp:
        if args.mtp_from:
            print("the model has its own multi-token-prediction layer; --mtp-from is not needed")
        return
    if not args.mtp_from:
        print("note: this model has no multi-token-prediction layer, so fast writing (mtp) will be off. If it was\n"
              "      saved with transformers (for example by Heretic), add --mtp-from with the original model,\n"
              "      e.g. --mtp-from Qwen/Qwen3.5-4B")
        return
    print("taking the multi-token-prediction layer from %s ..." % args.mtp_from, flush=True)
    p, nb = mtp_tensors(args.mtp_from, args.tmp_dir)
    h, _ = read_header(p)
    fc = [info["shape"] for raw, info in h.items() if normalize(raw) == "mtp.fc.weight"]
    if not fc or fc[0][0] != conv.t["hidden_size"]:
        sys.exit("error: the layer in %s doesn't fit this model (a different model size?)" % args.mtp_from)
    conv.process_file(p)
    print("        done (%d MB)" % (nb >> 20), flush=True)
    if not args.keep:
        remove_file(p)


def convert_draft(src, out, prec, target_cfg=None, tmp_dir="hf_download_tmp", keep=False):
    # Convert a DFlash / DFlash2 draft checkpoint into its own small file for the engine.
    # The draft uses the embedding and output head of the target model; those are not copied.
    if os.path.isdir(src):
        d = src
        get = lambda fn: os.path.join(d, fn)
        files = sorted(f for f in os.listdir(d) if f.endswith(".safetensors"))
    else:
        from huggingface_hub import hf_hub_download
        get = lambda fn: hf_hub_download(src, fn, local_dir=tmp_dir)
        try:
            index = json.load(open(get_retry(get, "model.safetensors.index.json"), encoding="utf-8"))
            files = sorted(set(index["weight_map"].values()))
        except Exception:
            files = ["model.safetensors"]
    cfg = json.load(open(get("config.json"), encoding="utf-8"))
    dc = cfg.get("dflash_config") or {}
    g = lambda k, d=0: cfg.get(k, d) if cfg.get(k) is not None else d
    ids = dc.get("target_layer_ids") or cfg.get("target_layer_ids")
    if not ids:
        sys.exit("error: %s has no dflash_config.target_layer_ids" % src)
    if float(dc.get("output_multiplier", 1.0)) != 1.0 or dc.get("final_logit_softcapping") or float(dc.get("input_embedding_scale", 1.0)) != 1.0:
        sys.exit("error: this draft uses output_multiplier/softcapping/input_embedding_scale, which the engine does not support yet")
    v2 = 1 if ("DFlash2" in " ".join(cfg.get("architectures") or []) or dc.get("selector_rank")) else 0
    H, NL = cfg["hidden_size"], cfg["num_hidden_layers"]
    hd = g("head_dim", H // cfg["num_attention_heads"])
    rp = cfg.get("rope_parameters") or {}
    prf = rp.get("partial_rotary_factor", cfg.get("partial_rotary_factor", 1.0))
    block = int(dc.get("block_size", cfg.get("block_size", 16)))
    mask = dc.get("mask_token_id")
    if mask is None:
        sys.exit("error: %s has no dflash_config.mask_token_id" % src)
    vals = [H, NL, cfg["num_attention_heads"], cfg["num_key_value_heads"], hd, cfg["intermediate_size"],
            block, mask, len(ids)] + list(ids) + [0] * (8 - len(ids)) + [
            int(dc.get("selector_rank", 0)), int(dc.get("selector_top_k", 0)),
            int(dc.get("conv_kernel_size", 0)), int(dc.get("conv_group_size", 0)),
            g("sliding_window", 2048), v2, cfg["vocab_size"],
            int(dc.get("num_target_layers") or cfg.get("num_target_layers") or max(ids) + 1),
            int(hd * prf)]
    lt = [1 if x == "full_attention" else 0 for x in (cfg.get("layer_types") or ["full_attention"] * NL)]
    eps = float(cfg.get("rms_norm_eps", 1e-6))
    theta = float(rp.get("rope_theta", cfg.get("rope_theta", 1e7)))
    if target_cfg is not None:
        t = target_cfg.get("text_config", target_cfg)
        if cfg["vocab_size"] != t["vocab_size"] or H != t["hidden_size"]:
            sys.exit("error: the draft in %s does not fit this model (vocab/hidden size)" % src)
        if max(ids) >= t["num_hidden_layers"]:
            sys.exit("error: draft capture layers out of range for this model" % ())
    qt = {"q4": T_Q4, "q8": T_Q8, "f32": T_F32}[prec]
    w = Writer(out, 0)
    seen = set()
    def handle(path, base, raw, info):
        name = raw
        for pre in ("model.",):
            if name.startswith(pre):
                name = name[len(pre):]
        if name.startswith("embed_tokens") or name.startswith("lm_head"):
            return   # the draft uses the target model's embedding and output head
        if name.startswith("candidate_selector.") and not name.endswith(".weight"):
            name += ".weight"   # codebooks saved as bare embeddings
        shape = info["shape"]
        x = load_tensor(path, base, info)
        if len(shape) == 1 or name.endswith("base_kernel"):
            w.add(name, T_F32, shape, np.ascontiguousarray(x.reshape(-1), dtype=np.float32).tobytes())
        else:
            x2 = x.reshape(-1, shape[-1]).astype(np.float32, copy=False)
            q = qt if shape[-1] % QB == 0 else T_F32
            w.add(name, q, shape, encode(x2, q))
        seen.add(name)
    for i, fn in enumerate(files):
        print("[draft %d/%d] %s ..." % (i + 1, len(files), fn), flush=True)
        p = get(fn) if not os.path.isdir(src) else os.path.join(src, fn)
        h, base = read_header(p)
        for raw, info in sorted(h.items()):
            if raw != "__metadata__":
                handle(p, base, raw, info)
        if not keep and not os.path.isdir(src):
            remove_file(p)
    for need in ("fc.weight", "hidden_norm.weight", "norm.weight"):
        if need not in seen:
            sys.exit("error: %s is missing %s" % (src, need))
    w.finish(vals, lt, eps, theta, b"", magic=b"DFLASH1")
    print("draft done: %s (%.2f GB)" % (out, os.path.getsize(out) / 1e9), flush=True)


def remove_file(path):
    """Delete a converted shard. On Windows a file can stay locked for a moment after reading."""
    import gc
    for attempt in range(5):
        try:
            os.remove(path)
            return
        except PermissionError:
            gc.collect()
            time.sleep(1)
        except FileNotFoundError:
            return
    print("        note: could not delete %s (delete it yourself when done)" % path, flush=True)


def thinking_default(template):
    """The chat template says whether the model thinks unless told otherwise (1) or only when asked (2)."""
    if not template:
        return 0
    if "enable_thinking is defined and enable_thinking is true" in template:
        return 2
    return 1


def read_template(get):
    for fn in ("chat_template.jinja", "tokenizer_config.json"):
        try:
            p = get(fn)
        except Exception:
            continue
        if p and os.path.exists(p):
            txt = open(p, encoding="utf-8").read()
            if fn.endswith(".json"):
                txt = json.loads(txt).get("chat_template") or ""
                txt = txt if isinstance(txt, str) else json.dumps(txt)
            if txt:
                return txt
    return ""


def get_retry(get, fn, tries=6):
    """Downloads one file, trying again when the connection breaks. Hugging Face's newer download
    system (Xet) sometimes fails on a slow or unstable line; after two failures the plain HTTP
    download is used instead."""
    for attempt in range(1, tries + 1):
        try:
            return get(fn)
        except KeyboardInterrupt:
            raise
        except Exception as e:
            if attempt == tries:
                raise
            print("        download failed (%s); trying again (%d of %d) ..." % (str(e).splitlines()[0][:120], attempt + 1, tries),
                  flush=True)
            if attempt >= 2:
                os.environ["HF_HUB_DISABLE_XET"] = "1"
                try:
                    import huggingface_hub.constants as hc
                    hc.HF_HUB_DISABLE_XET = True
                except Exception:
                    pass
            time.sleep(min(60, 5 * 2 ** (attempt - 1)))


def check_architecture(cfg, name):
    """Stop with a clear message before anything big is downloaded: the engine only has
    code for Qwen models that mix attention and Gated DeltaNet layers, and for MiniCPM5."""
    t = cfg.get("text_config", cfg)
    if "linear_num_key_heads" in t:
        return
    if "minicpm5" in cfg.get("model_type", "") + t.get("model_type", ""):   # MiniCPM5-15B-A2.5B
        return
    arch = ", ".join(cfg.get("architectures") or []) or "unknown"
    sys.exit("%s is not a Qwen3.5 / Qwen3.6 / Qwen4 or MiniCPM5 model (model_type %s, architecture %s), so it cannot "
             "be made into a .vklm file. vkllm only runs the Qwen models listed under \"Which model?\" "
             "in README.md." % (name, t.get("model_type", "unknown"), arch))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", help="output .vklm file")
    ap.add_argument("--hf-dir", help="folder with config.json and *.safetensors")
    ap.add_argument("--download", metavar="REPO", help="download from Hugging Face, e.g. Qwen/Qwen4-35B-A3B")
    ap.add_argument("--tmp-dir", default="hf_download_tmp", help="where shards are downloaded (with --download)")
    ap.add_argument("--keep", action="store_true", help="keep downloaded shards")
    ap.add_argument("--tokenizer", help="tokenizer.json to use (default: from the model folder)")
    ap.add_argument("--experts", default="q4", choices=["q4", "q8", "f32"])
    ap.add_argument("--engram", default="q4", choices=["q4", "q8", "f32"])
    ap.add_argument("--dense", default="q8", choices=["q4", "q8", "f32"])
    ap.add_argument("--vision", default="f16", choices=["f16", "q8", "f32"], help="image encoder precision")
    ap.add_argument("--no-vision", action="store_true", help="leave out the image encoder")
    ap.add_argument("--no-mtp", action="store_true", help="leave out the multi-token-prediction layer")
    ap.add_argument("--mtp-from", metavar="SRC", help="take the multi-token-prediction layer from this repo or folder "
                    "(for models saved without it, e.g. by Heretic)")
    ap.add_argument("--jev", default="auto", choices=["auto", "on", "off"],
                    help="JEV decision model: pack head.safetensors + judge_config.json and merge the adapter/ LoRA (auto = if present)")
    ap.add_argument("--draft-model", metavar="SRC", help="also convert a DFlash draft model (repo or folder) into <output>.draft")
    ap.add_argument("--draft-prec", default="q8", choices=["q4", "q8", "f32"], help="draft weight precision")
    args = ap.parse_args()
    t0 = time.time()

    if args.draft_model and not args.download and not args.hf_dir:
        convert_draft(args.draft_model, args.out, args.draft_prec, tmp_dir=args.tmp_dir, keep=args.keep)
        return
    if not args.download and not args.hf_dir:
        ap.error("give --hf-dir or --download (or --draft-model to convert only a draft)")

    if args.download:
        from huggingface_hub import hf_hub_download
        d = args.tmp_dir
        get = lambda fn: hf_hub_download(args.download, fn, local_dir=d)
        cfg = json.load(open(get("config.json"), encoding="utf-8"))
        check_architecture(cfg, args.download)
        tok = args.tokenizer
        if not tok:
            try:
                tok = get("tokenizer-compat/tokenizer.json")
            except Exception:
                tok = get("tokenizer.json")
        try:
            index = json.load(open(get("model.safetensors.index.json"), encoding="utf-8"))
            files = sorted(set(index["weight_map"].values()))
        except Exception:   # small models come as one file without an index
            files = ["model.safetensors"]
        conv = Converter(args, cfg, tok)
        conv.vals[49] = thinking_default(read_template(get))
        for i, fn in enumerate(files):
            print("[%d/%d] downloading %s ..." % (i + 1, len(files), fn), flush=True)
            p = get_retry(get, fn)
            print("        converting ...", flush=True)
            conv.process_file(p)
            if not args.keep:
                remove_file(p)
        add_mtp(conv, args)
        conv.finish()
        if args.draft_model:
            convert_draft(args.draft_model, args.out + ".draft", args.draft_prec, target_cfg=cfg,
                          tmp_dir=args.tmp_dir, keep=args.keep)
    else:
        if not args.hf_dir:
            ap.error("give --hf-dir or --download")
        d = args.hf_dir
        cfg = json.load(open(os.path.join(d, "config.json"), encoding="utf-8"))
        check_architecture(cfg, args.hf_dir)
        tok = args.tokenizer
        for cand in ("tokenizer-compat/tokenizer.json", "tokenizer.json"):
            if not tok and os.path.exists(os.path.join(d, cand)):
                tok = os.path.join(d, cand)
        if not tok:
            ap.error("tokenizer.json not found, pass --tokenizer")
        files = sorted(f for f in os.listdir(d) if f.endswith(".safetensors") and f != "head.safetensors")   # head = JEV decision head
        conv = Converter(args, cfg, tok)
        has_jev = all(os.path.exists(os.path.join(d, f)) for f in ("head.safetensors", "judge_config.json"))
        if args.jev == "on" and not has_jev:
            ap.error("--jev on: head.safetensors / judge_config.json not found in " + d)
        if args.jev != "off" and has_jev:
            conv.load_jev(d)
        conv.vals[49] = thinking_default(read_template(lambda fn: os.path.join(d, fn)))
        for i, fn in enumerate(files):
            print("[%d/%d] converting %s" % (i + 1, len(files), fn), flush=True)
            conv.process_file(os.path.join(d, fn))
        add_mtp(conv, args)
        conv.finish()
        if args.draft_model:
            convert_draft(args.draft_model, args.out + ".draft", args.draft_prec, target_cfg=cfg,
                          tmp_dir=args.tmp_dir, keep=args.keep)
    print("done: %s (%.1f GB) in %.0f min" % (args.out, os.path.getsize(args.out) / 1e9, (time.time() - t0) / 60))


if __name__ == "__main__":
    main()
