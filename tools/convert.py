"""Convert official Qwen weights (Hugging Face safetensors) into one .vklm file for the
vkllm engine. Supported: Qwen4-35B-A3B, and the smaller Qwen3.5 / Qwen3.6 models
(Qwen3.5-0.8B, -2B, -4B, -9B, -27B, -35B-A3B, Qwen3.6-27B, -35B-A3B), MiniCPM5 and
Llama-style models (LlamaForCausalLM: MiniCPM5-1B / 2B, Llama 3.x, SmolLM2).

Two ways to use it:

  1) Let it download for you, one shard at a time (needs only ~4 GB of extra disk):
       python convert.py --download Qwen/Qwen4-35B-A3B  qwen4-35b-a3b.vklm
       python convert.py --download Qwen/Qwen3.5-4B     qwen3.5-4b.vklm

  2) Convert a folder you already downloaded:
       python convert.py --hf-dir C:\\models\\Qwen4-35B-A3B  qwen4-35b-a3b.vklm

Precision options (default = good quality, ~32 GB):
  --experts q4|q8|f32   the 256 experts per layer (most of the model)       default q4
  --engram  q4|q8|f32   the 20B-parameter n-gram table (stays on the SSD)   default q4
  --dense   q8|q4|q3|kf4|f32  everything else (attention, DeltaNet, embeddings)   default q8; q3 = asymmetric 3-bit, used only where the width is a multiple of 256 (else q4); kf4 = the 16-level KF4 grid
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

LlamaForCausalLM models ("model_type": "llama": MiniCPM5-1B / 2B, Llama 3.x, SmolLM2, ...; also "mistral" with a byte-level tokenizer) are plain dense
decoders and convert like the Qwen3.5 dense models (--dense q8|q4|f32; tied embeddings, q/k/v/o and MLP biases and the Llama-3 / linear / YaRN
rope_scaling of the config are handled; the scaled RoPE table is stored as a "rope.inv_freq" tensor). The chat template is detected (ChatML or
Llama-3 headers) and stored; SentencePiece tokenizers (Llama 2, Mistral 7B) and sliding-window attention are not supported:
       python convert.py --download openbmb/MiniCPM5-1B minicpm5-1b.vklm --dense q8
       python convert.py --download meta-llama/Llama-3.2-3B-Instruct llama-3.2-3b.vklm --dense q4

Inkling-2-Mini (looped MoE, "inkling2_loop") comes as a llama.cpp GGUF (e.g. the abliterated
OBLITERATUS/Inkling-2-Mini-OBLITERATED IQ4_NL file). Convert it with --gguf: the weights are dequantized and
quantized again (--experts for the 128 experts per layer, --dense for the rest; norms, convolutions, routers and
the loop controllers stay f32). "iq4nl" keeps the IQ4_NL tensors exactly as they are in the file (no second quantization,
the same size as q4; other tensor types become q8):       python convert.py --gguf Inkling-2-Mini-OBLITERATED-v2e-IQ4_NL.gguf --experts iq4nl --dense iq4nl inkling-2-mini.vklm
       Multi-shard: pass any <name>-00001-of-000NN.gguf; the sibling shards are discovered and merged automatically.
LoRA adapters (any PEFT-style adapter_model.safetensors / adapter_bf16.safetensors with lora_A / lora_B tensors of linear layers)
are merged into the weights while converting, from the original BF16 weights, so nothing is rounded twice:
  --lora FILE.safetensors    merge W + (alpha / r) * B A into every tensor the adapter names (repeat for several adapters)
  --lora-alpha FLOAT         lora_alpha; default: adapter_config.json next to the file, else the file's metadata, else r (scale 1)
  --lora-allow-unmatched     only warn about adapter modules that match no weight (default: stop with an error)
       python convert.py --hf-dir C:\\models\\Qwen4-35B-A3B --lora adapter.safetensors --lora-alpha 32 qwen4-tuned.vklm
tools/requant.py does the same on a .vklm file you already have (only the matched tensors are re-encoded).

SoloSpec draft adapters (two-pass speculative decoding with the same weights, a sidecar the engine
applies on the fly; the base model still verifies every guessed token, so outputs do not change):
  --solospec-adapter DIR     read DIR/adapter_config.json + DIR/adapter_model.safetensors (and DIR/litetree/
                             if present) and write the LoRA A / B matrices + target module map + model
                             fingerprint into <out>.solospec (set solospec = that file in vkllm.ini)
  --solospec-q8              store the A / B matrices as q8 rows instead of fp16 (half the sidecar size)


Needs numpy and, for repo downloads, huggingface_hub.
Manual CPU text packages (fixed format, no quantization switches, sources retained):
  --download nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4 lightning.vklm
  --download nvidia/Nemotron-Labs-Cascade-3-30B-A3B cascade.vklm
  --download google/diffusiongemma-26B-A4B-it diffusion.vklm
Use --hf-dir PATH for a pinned local snapshot. Lightning requires Hugging Face tokenizers.
"""
import argparse, concurrent.futures as cf, json, math, os, re, struct, sys, tempfile, time
import numpy as np
if __package__:
    from . import loopres
else:
    import loopres

T_F32, T_Q8, T_Q4, T_I64, T_F16 = 0, 1, 2, 3, 4
T_Q3, T_Q2A = 6, 7   # asymmetric 3 / 2-bit blocks (see src/kernels.h)
T_IQ4NL = 8          # llama.cpp's IQ4_NL kept as it is (Inkling-2 GGUF files only): Q4 layout, nibble = index into a value table
T_KF4 = 9            # the 16-level KF4 grid (QEngine): Q4 layout, nibble = index into the KF4 value table
T_Q8A64 = 10         # MLX affine groups of 64, BF16 scale and bias, unsigned byte codes
T_RP_Q8, T_RP_Q4, T_RP_KF4 = 40, 41, 42  # repacked 4-row tiles (rows % 4 == 0, cols % 256 == 0)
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


# the KF4 levels (QEngine's grid: magnitudes 0.046, 0.1396, 0.2374, 0.3423, 0.458, 0.5914, 0.7577, 1.0
# mirrored, x 127 like IQ4_NL's table; decode: value = scale * KF4_VALUES[idx])
KF4_VALUES = (-127, -96, -75, -58, -43, -30, -18, -6, 6, 18, 30, 43, 58, 75, 96, 127)


def quant_kf4(x):
    """16-level KF4 blocks of 32 with one fp16 scale: searches candidate scales around amax / 127
    to minimize block squared error (same 0.5 bytes per weight as q4, and same
    value = scale * table[idx] convention as src/kernels.c)."""
    rows, cols = x.shape
    b = x.reshape(rows, cols // QB, QB)
    amax = np.abs(b).max(-1, keepdims=True)
    L = np.array(KF4_VALUES, np.float32)
    best_idx, best_d, best_e = None, None, None
    for div in (127.0, 121.0, 115.0, 109.0):
        d = (amax / div).astype(np.float16).astype(np.float32)
        nz = np.divide(b, d, out=np.zeros_like(b), where=d != 0)
        idx = np.abs(nz[:, :, :, None] - L[None, None, None, :]).argmin(-1).astype(np.uint8)
        rec = L[idx] * d
        e = ((rec - b) ** 2).sum(-1, keepdims=True)
        if best_idx is None:
            best_idx, best_d, best_e = idx, d, e
        else:
            better = e < best_e
            best_idx = np.where(better[..., 0][..., None], idx, best_idx)
            best_d = np.where(better, d, best_d)
            best_e = np.minimum(e, best_e)
    packed = (best_idx[..., :16] | (best_idx[..., 16:] << 4)).reshape(rows, cols // 2)
    return np.concatenate([best_d[..., 0].astype(np.float16).view(np.uint8).reshape(rows, -1), packed], axis=1)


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
    fn = quant_q8 if qtype == T_Q8 else quant_q4 if qtype == T_Q4 else quant_kf4
    step = max(1, (1 << 22) // x.shape[1])  # ~4M values per work item
    parts = list(POOL.map(lambda r: fn(np.ascontiguousarray(x[r:r + step])), range(0, x.shape[0], step)))
    return b"".join(p.tobytes() for p in parts)


def row_bytes(qtype, cols):
    if qtype == T_Q8A64:
        if cols <= 0 or cols % 64:
            raise ValueError("affine64 requires complete 64-value groups")
        return cols + 4 * (cols // 64)
    nb = cols // QB
    return {T_F32: cols * 4, T_Q8: nb * 2 + cols, T_Q4: nb * 2 + cols // 2, T_IQ4NL: nb * 2 + cols // 2, T_KF4: nb * 2 + cols // 2, T_I64: cols * 8, T_F16: cols * 2,
            T_Q3: 4 + nb * 2 + nb // 8 * 96, T_Q2A: 4 + nb * 2 + nb // 8 * 64,
            T_RP_Q8: nb * 2 + cols, T_RP_Q4: nb * 2 + cols // 2, T_RP_KF4: nb * 2 + cols // 2}[qtype]


def unrepack_raw(raw, rp_type, cols):
    """Exact inverse of weight_repack_tile: WT_RP_* 4-row tiles -> standard WT_Q8 / WT_Q4 / WT_KF4 bytes."""
    if rp_type not in (T_RP_Q8, T_RP_Q4, T_RP_KF4):
        raise ValueError("unrepack_raw requires WT_RP_Q8 / WT_RP_Q4 / WT_RP_KF4")
    if cols <= 0 or cols % 256:
        raise ValueError("WT_RP_* requires cols % 256 == 0")
    nb = cols // QB
    ngrp = nb // 8
    wb = 256 if rp_type == T_RP_Q8 else 128
    gsz = 64 + 4 * wb
    tile_bytes = ngrp * gsz
    if len(raw) % tile_bytes:
        raise ValueError("WT_RP_* buffer is not a whole number of 4-row tiles")
    ntiles = len(raw) // tile_bytes
    a = np.frombuffer(raw, dtype=np.uint8).reshape(ntiles, ngrp, gsz)
    sc = a[:, :, :64].reshape(ntiles, ngrp, 4, 16).transpose(0, 2, 1, 3).reshape(ntiles * 4, nb * 2)
    w = a[:, :, 64:].reshape(ntiles, ngrp, 4, wb)
    if rp_type == T_RP_Q8:
        q = w.reshape(ntiles, ngrp, 4, 4, 2, 8, 4).transpose(0, 2, 1, 5, 4, 3, 6).reshape(ntiles * 4, cols)
    else:
        q = w.reshape(ntiles, ngrp, 4, 4, 8, 4).transpose(0, 2, 1, 4, 3, 5).reshape(ntiles * 4, cols // 2)
    return np.concatenate([sc, q], axis=1).tobytes()



# Opt-in requant pilot contract, not an option for raw HF conversion.
# Normal conversion keeps v2. Older metadata/planning/runtime readers reject v3.
DENSE_PILOT_VERSION = 3
DENSE_PILOT_META = "vkllm.dense_layout"
DENSE_PILOT_HEAD = struct.Struct("<8sIIQ")
DENSE_PILOT_MODES = {"q4": 1, "q3": 2, "mixed": 3, "importance": 4}
DENSE_PILOT_MAX_Q2A_ERROR_RATIO = 2.0
DENSE_PILOT_MAX_REPORT = 4 << 20
DENSE_PILOT_DIRECTORY_MAX = 8192
DENSE_PILOT_NAME = re.compile(r"layers\.(0|[1-9][0-9]{0,2})\.mlp\.(gate|up|down)_proj\.weight")
DENSE_PILOT_SOURCE = (T_F32, T_Q8, T_Q4, T_Q3, T_KF4, T_RP_Q8, T_RP_Q4, T_RP_KF4)


def dense_pilot_read_exact(file, size):
    b = file.read(size)
    if len(b) != size:
        raise ValueError("short native model read")
    return b


def dense_pilot_tokenizer(blob, vocab):
    """Validate the same little-endian tokenizer envelope as the v3 runtime."""
    pos, extent = 0, len(blob)

    def take(width):
        nonlocal pos
        if width > extent - pos:
            raise ValueError("short native tokenizer stream")
        data = int.from_bytes(blob[pos:pos + width], "little")
        pos += width
        return data

    nv = take(4)
    if not 0 < nv <= vocab:
        raise ValueError("unsupported native tokenizer vocabulary")
    for _ in range(nv):
        size = take(2)
        if size > extent - pos:
            raise ValueError("invalid native tokenizer piece extent")
        pos += size
    merges = take(4)
    if merges > min(1 << 20, (extent - pos) // 8):
        raise ValueError("native tokenizer merge count out of bounds")
    for _ in range(merges * 2):
        if take(4) >= nv:
            raise ValueError("invalid native tokenizer merge ID")
    specials = take(4)
    if specials > min(nv, (extent - pos) // 4):
        raise ValueError("native tokenizer special count out of bounds")
    for _ in range(specials):
        if take(4) >= nv:
            raise ValueError("invalid native tokenizer special ID")
    if pos == extent:
        return  # historical implicit flags
    flags = take(4)
    if pos != extent or flags & ~0x3FF or (flags & 0x7F if flags & 0x80 else flags & 0x300):
        raise ValueError("unsupported native tokenizer trailer")


def dense_pilot_text_shapes(f, cfg, layer_types, seen):
    """Check v3 text shapes and optional RoPE before conversion opens an output."""
    d, nl, v, nh, nkv, hd, rot = cfg[:7]
    nk, nv, dk, dv, k = cfg[7:12]
    inter = cfg[30]

    def matrix(n, rows, cols, optional=False):
        e = seen.get(n)
        return optional if e is None else e[1] not in (T_F16, T_I64) and e[2] == (rows, cols)

    def floats(n, elems, optional=False):
        e = seen.get(n)
        return optional if e is None else e[1] == T_F32 and e[4] == elems * 4

    def require_shape(ok, name):
        if not ok:
            raise ValueError("unsupported dense pilot tensor shape/encoding: " + name)

    require_shape(matrix("embed_tokens.weight", v, d), "embed_tokens.weight")
    require_shape(matrix("lm_head.weight", v, d, True), "lm_head.weight")
    require_shape(floats("norm.weight", d), "norm.weight")
    if not 0 <= cfg[23] < v or (cfg[35] == 4 and not -1 <= cfg[56] < v):
        raise ValueError("invalid dense pilot EOS/BOS ID")
    for n, elems, ok in (("rope.inv_freq", rot // 2 + 1, rot > 0),
                         ("rope.dyn", 2, rot > 2), ("rope.long", 2 + rot, rot > 0)):
        if n in seen:
            require_shape(ok and floats(n, elems), n)
            f.seek(seen[n][3])
            values = struct.unpack("<" + "f" * elems, dense_pilot_read_exact(f, elems * 4))
            if not all(math.isfinite(x) and x > 0 for x in values):
                raise ValueError("invalid positive native RoPE table: " + n)
    chat = seen.get("chat.default_system")
    if chat is not None and (chat[1] != T_I64 or len(chat[2]) != 1 or chat[4] >= 1 << 20):
        raise ValueError("unsupported chat.default_system encoding")
    fulls = [l for l in range(nl) if layer_types[l]]
    if not fulls or (2 in layer_types[:nl] and cfg[60] < 1):
        raise ValueError("unsupported dense pilot attention layer geometry")
    first_q = "layers.%d.self_attn.q_proj.weight" % fulls[0]
    qrows = nh * hd
    if matrix(first_q, qrows * 2, d):
        qrows *= 2
    else:
        require_shape(matrix(first_q, qrows, d), first_q)

    def layer(pre, full):
        matrices = [("mlp.gate_proj.weight", inter, d), ("mlp.up_proj.weight", inter, d),
                    ("mlp.down_proj.weight", d, inter)]
        vectors = [("input_layernorm.weight", d, False), ("post_attention_layernorm.weight", d, False),
                   ("mlp.gate_proj.bias", inter, True), ("mlp.up_proj.bias", inter, True),
                   ("mlp.down_proj.bias", d, True)]
        if full:
            kv = nkv * hd
            matrices += [("self_attn.q_proj.weight", qrows, d), ("self_attn.k_proj.weight", kv, d),
                         ("self_attn.v_proj.weight", kv, d), ("self_attn.o_proj.weight", d, nh * hd)]
            vectors += [("self_attn.q_proj.bias", qrows, True), ("self_attn.k_proj.bias", kv, True),
                        ("self_attn.v_proj.bias", kv, True), ("self_attn.o_proj.bias", d, True),
                        ("self_attn.q_norm.weight", hd, True), ("self_attn.k_norm.weight", hd, True)]
        else:
            if not (1 <= nk <= nv <= 256 and nv % nk == 0 and 1 <= dk <= 512 and 1 <= dv <= 512 and 1 <= k <= 64):
                raise ValueError("invalid dense pilot recurrence geometry")
            vd, cd = nv * dv, 2 * nk * dk + nv * dv
            matrices += [("linear_attn.in_proj_qkv.weight", cd, d), ("linear_attn.in_proj_z.weight", vd, d),
                         ("linear_attn.in_proj_b.weight", nv, d), ("linear_attn.in_proj_a.weight", nv, d),
                         ("linear_attn.out_proj.weight", d, vd)]
            vectors += [("linear_attn.conv1d.weight", cd * k, False), ("linear_attn.A_log", nv, False),
                        ("linear_attn.dt_bias", nv, False), ("linear_attn.norm.weight", dv, False)]
        for n, rows, cols in matrices:
            require_shape(matrix(pre + n, rows, cols), pre + n)
        for n, elems, optional in vectors:
            require_shape(floats(pre + n, elems, optional), pre + n)

    for l in range(nl):
        layer("layers.%d." % l, layer_types[l])
    if cfg[34]:
        for n in ("mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight", "mtp.norm.weight"):
            require_shape(floats(n, d), n)
        require_shape(matrix("mtp.fc.weight", d, 2 * d), "mtp.fc.weight")
        layer("mtp.layers.0.", True)


def dense_pilot_directory(f, output=False):
    """Bounded, strict directory for the explicit pilot only, not a legacy validator."""
    if sys.byteorder != "little":
        raise ValueError("dense layout pilot needs a little-endian host")
    import stat
    st = os.fstat(f.fileno())
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("the dense layout pilot needs a local regular native file")
    extent = st.st_size
    hs, ds = struct.Struct(HEADER_FMT), struct.Struct(DIR_FMT)
    f.seek(0)
    h = hs.unpack(dense_pilot_read_exact(f, hs.size))
    magic, ver, count, diroff, tokoff, toksize = h[:6]
    if output:
        admissible = (magic, ver) == (b"VKLLM001", DENSE_PILOT_VERSION)
    else:
        admissible = magic in (b"VKLLM001", b"QWEN4PC1") and ver == VERSION
    if (not admissible or not 0 < count <= DENSE_PILOT_DIRECTORY_MAX
            or not hs.size <= tokoff <= diroff <= extent
            or not 12 <= toksize <= min(diroff - tokoff, 64 << 20)
            or diroff % 8 or count * ds.size != extent - diroff):
        raise ValueError("unsupported native header, version, or section extent for dense layout")
    cfg, lt = h[6:6 + CFG_N], h[-1]
    d, nl, v, nh, nkv, hd, rot = cfg[:7]
    family, inter = cfg[35], cfg[30]
    if (family not in (1, 4) or (family == 4 and cfg[57] & 2)
            or cfg[12] != 0 or cfg[13] != 0 or cfg[18] != -1 or cfg[16] not in (0, 1)
            or cfg[24] != 0 or cfg[52] != 0 or cfg[39] != 0 or not 0 <= cfg[34] <= 1
            or any(s < 0 or s > rot // 2 for s in cfg[31:34])
            or any(cfg[i] for i in (14, 15, 19))
            or not 0 <= cfg[7] <= 256 or not 0 <= cfg[8] <= 256
            or not 0 <= cfg[9] <= 512 or not 0 <= cfg[10] <= 512
            or not 0 <= cfg[25] <= 1024 or not 0 <= cfg[26] <= 16384 or not 0 <= cfg[27] <= 256
            or not 0 <= cfg[17] <= 65536
            or not 5 <= nl <= 256 or not 1 <= d <= 65536 or not 1 <= inter <= 65536
            or not 1 <= v <= 1048576 or not 1 <= nkv <= nh <= 256 or nh % nkv
            or not 1 <= hd <= 1024 or rot < 0 or rot > hd or rot % 2
            or any(t not in ((0, 1) if family == 1 else (1, 2)) for t in lt[:nl])
            or not math.isfinite(h[-3]) or h[-3] <= 0 or not math.isfinite(h[-2]) or h[-2] <= 0):
        raise ValueError("dense layout pilot needs a supported text-only dense Qwen3.5/3.6 or plain Llama-style model")
    f.seek(tokoff)
    dense_pilot_tokenizer(dense_pilot_read_exact(f, toksize), v)
    f.seek(diroff)
    entries, seen = [], {}
    for _ in range(count):
        name_pad, qt, nd, *extent_shape = ds.unpack(dense_pilot_read_exact(f, ds.size))
        raw_name, sep, padding = name_pad.partition(b"\0")
        if (not raw_name or not sep or any(padding) or any(b < 32 or b > 126 for b in raw_name)):
            raise ValueError("invalid native tensor name")
        name = raw_name.decode("ascii")
        dims, off, nb = extent_shape[:4], extent_shape[4], extent_shape[5]
        if (name in seen or not 0 <= nd <= 4 or any(dims[nd:])
                or any(not 0 < a <= (1 << 31) - 1 for a in dims[:nd])
                or not hs.size <= off <= tokoff or not 0 < nb <= tokoff - off or off % 8):
            raise ValueError("duplicate or invalid native tensor extent: " + name)
        shape = tuple(dims[:nd])
        cols = shape[-1] if shape else 1
        known = (T_F32, T_Q8, T_Q4, T_I64, T_F16, T_Q3, T_Q2A, T_IQ4NL, T_KF4, T_RP_Q8, T_RP_Q4, T_RP_KF4)
        if (qt not in known or (not output and qt == T_Q2A)
                or (qt not in (T_F32, T_I64, T_F16) and not nd)
                or cols % (256 if qt in (T_Q3, T_Q2A, T_RP_Q8, T_RP_Q4, T_RP_KF4) else 1 if qt in (T_F32, T_I64, T_F16) else QB)
                or (qt in (T_RP_Q8, T_RP_Q4, T_RP_KF4) and (math.prod(shape[:-1]) < 4 or math.prod(shape[:-1]) % 4))
                or nb != math.prod(shape[:-1]) * row_bytes(qt, cols)):
            raise ValueError("invalid or unsupported native tensor packing: " + name)
        if (".cols." in name or ".mlp.experts." in name or ".mlp.shared_expert" in name
                or ".ple.engram" in name or (not output and name == DENSE_PILOT_META)):
            raise ValueError("stale column / routed / reserved tensor not supported: " + name)
        e = (name, qt, shape, off, nb)
        seen[name] = e
        entries.append(e)
    end = hs.size
    for name, _, _, off, nb in sorted(entries, key=lambda e: e[3]):
        if off < end:
            raise ValueError("overlapping or aliased native tensors are unsupported: " + name)
        end = off + nb
    dense_pilot_text_shapes(f, cfg, lt, seen)
    return h, entries, extent


def dense_pilot_role(name, layers):
    """Return the only role the v3 policy may quantize; keep edge layers intact."""
    m = DENSE_PILOT_NAME.fullmatch(name)
    return m[2] if m and 2 <= int(m[1]) < layers - 2 else None


def dense_pilot_reason(role, cols, source_type, coverage):
    if role is None:
        return "protected"
    if cols % 256:
        return "width-not-divisible-by-256"
    if source_type not in DENSE_PILOT_SOURCE:
        return "unsupported-source-codec"
    return "calibrated" if coverage == "covered" else coverage


def dense_pilot_type(mode, role, weighted_sse=None):
    if mode == "q4":
        return T_Q4
    if mode == "q3" or role == "down":
        return T_Q3
    if mode == "importance":
        if role in ("gate", "up") and weighted_sse is not None:
            q2a, q3 = weighted_sse["q2a"], weighted_sse["q3"]
            if q3 > 0.0 and q2a <= DENSE_PILOT_MAX_Q2A_ERROR_RATIO * q3:
                return T_Q2A
        return T_Q3
    return T_Q2A


def dense_pilot_row_overhead(qt, cols):
    """Bytes per row for scales/minima, not file/padding overhead."""
    nb = cols // QB
    if qt in (T_Q3, T_Q2A):
        return 4 + nb * 2
    return nb * 2 if qt in (T_Q8, T_Q4, T_IQ4NL, T_KF4, T_RP_Q8, T_RP_Q4, T_RP_KF4) else 0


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


LLAMA_TYPES = ("llama", "mistral")   # LlamaForCausalLM-style dense decoders: MiniCPM5-1B / 2B, Llama 3.x, Mistral (v0.3 / Nemo), SmolLM ...


def is_llama(cfg):
    t = cfg.get("text_config", cfg)
    return t.get("model_type", cfg.get("model_type")) in LLAMA_TYPES and "linear_num_key_heads" not in t


GEMMA4_TYPES = ("gemma4_text", "gemma4_unified_text", "gemma4", "gemma4_unified")   # Gemma 4 (text path): sliding + global layers, PLE / KV sharing in the E-models


def is_gemma4(cfg):
    t = cfg.get("text_config", cfg)
    return t.get("model_type", cfg.get("model_type")) in GEMMA4_TYPES


def gemma_rope(t):
    """Gemma 4's two RoPE tables as transformers computes them (float32 inv_freq of 'default' for the sliding layers and 'proportional' for the
    global ones: only the first partial_rotary_factor * head_dim / 2 frequencies turn, the others are 0, so the rotation leaves those dims as
    they are). Returns (sliding table[head_dim / 2], global table[global_head_dim / 2])."""
    rp = t["rope_parameters"]
    hd = int(t["head_dim"])
    ghd = t.get("global_head_dim") or max([int(v.get("head_dim", hd)) for v in (t.get("per_layer_config") or {}).values()] or [hd])   # newer transformers save per_layer_config instead
    ghd = int(ghd)
    s = rp["sliding_attention"]
    if s.get("rope_type", "default") != "default" or rp["full_attention"].get("rope_type") not in ("proportional", "default"):
        sys.exit("error: unsupported Gemma 4 rope_parameters %r" % rp)
    sl = (1.0 / (float(s["rope_theta"]) ** (np.arange(0, hd, 2, dtype=np.float32) / hd))).astype(np.float32)
    f = rp["full_attention"]
    base, prop = float(f["rope_theta"]), float(f.get("partial_rotary_factor", 1.0))
    if f.get("rope_type") == "default":
        gl = (1.0 / (base ** (np.arange(0, ghd, 2, dtype=np.float32) / ghd))).astype(np.float32)
    else:
        ang = int(prop * ghd // 2)
        gl = np.zeros(ghd // 2, np.float32)
        gl[:ang] = (1.0 / (base ** (np.arange(0, 2 * ang, 2, dtype=np.float32) / ghd))).astype(np.float32)
        gl /= float(f.get("factor", 1.0))
    return sl, gl


def rope_table(t, rot, theta):
    """RoPE scaling as transformers computes it (modeling_rope_utils): None for plain RoPE, else (inv_freq[rot / 2] as float32,
    attention-score multiplier). The multiplier is YaRN's attention factor squared: transformers scales cos and sin of both q and
    k by it, which scales every q.k by its square."""
    rs = t.get("rope_parameters") or t.get("rope_scaling") or {}
    typ = rs.get("rope_type") or rs.get("type") or "default"
    if typ == "default":
        return None
    dim = rot
    pos_freqs = theta ** (np.arange(0, dim, 2, dtype=np.float64) / dim)
    inv = 1.0 / pos_freqs
    mul = 1.0
    if typ == "linear":
        inv = inv / float(rs["factor"])
    elif typ == "llama3":
        factor, lo, hi = float(rs["factor"]), float(rs.get("low_freq_factor", 1.0)), float(rs.get("high_freq_factor", 4.0))
        old = float(rs.get("original_max_position_embeddings", 8192))
        wavelen = 2 * math.pi / inv
        out = np.where(wavelen > old / lo, inv / factor, inv)
        smooth = (old / wavelen - lo) / (hi - lo)
        smoothed = (1 - smooth) * out / factor + smooth * out
        medium = ~(wavelen < old / hi) & ~(wavelen > old / lo)
        inv = np.where(medium, smoothed, out)
    elif typ == "yarn":
        factor = float(rs["factor"])
        maxpos = float(t.get("max_position_embeddings", 2048))
        old = float(rs.get("original_max_position_embeddings") or maxpos)   # (the explicit factor is used as it is, like transformers 5)
        get_mscale = lambda s, m=1.0: 1.0 if s <= 1 else 0.1 * m * math.log(s) + 1.0
        af = rs.get("attention_factor")
        if af is None:
            ms, msa = rs.get("mscale"), rs.get("mscale_all_dim")
            af = get_mscale(factor, ms) / get_mscale(factor, msa) if ms and msa else get_mscale(factor)
        bf, bs = float(rs.get("beta_fast") or 32), float(rs.get("beta_slow") or 1)
        corr = lambda n: (dim * math.log(old / (n * 2 * math.pi))) / (2 * math.log(theta))
        low, high = corr(bf), corr(bs)
        if rs.get("truncate", True):
            low, high = math.floor(low), math.ceil(high)
        low, high = max(low, 0), min(high, dim - 1)
        if low == high:
            high += 0.001
        ramp = np.clip((np.arange(dim // 2, dtype=np.float64) - low) / (high - low), 0, 1)
        ext = 1 - ramp
        inv = (1.0 / (factor * pos_freqs)) * (1 - ext) + (1.0 / pos_freqs) * ext
        mul = float(af) ** 2
    elif typ in ("dynamic", "longrope"):
        return None   # length dependent: see rope_extra
    else:
        sys.exit("error: rope_scaling type %r is not supported (default, linear, llama3, yarn, dynamic and longrope are)" % typ)
    return inv.astype(np.float32), mul


def rope_extra(t, rot, theta):
    """The length-dependent RoPE types as transformers has them (the table changes with the sequence length of a forward pass):
    "dynamic" (NTK-aware: a bigger base once the sequence is longer than max_position_embeddings) -> ("rope.dyn", [factor, max positions]),
    "longrope" (Phi-3 style: short or long per-frequency factors, the long ones past original_max_position_embeddings, and an attention factor)
    -> ("rope.long", [original max positions, score multiplier, short factors..., long factors...]). The engine picks by its context setting."""
    rs = t.get("rope_parameters") or t.get("rope_scaling") or {}
    typ = rs.get("rope_type") or rs.get("type") or "default"
    maxpos = float(t.get("max_position_embeddings", 2048))
    if typ == "dynamic":
        return "rope.dyn", np.array([float(rs["factor"]), maxpos], np.float32)
    if typ == "longrope":
        orig = rs.get("original_max_position_embeddings") or t.get("original_max_position_embeddings")
        if orig:
            factor = maxpos / float(orig)
        else:
            orig, factor = maxpos, float(rs.get("factor", 1.0))
        af = rs.get("attention_factor")
        if af is None:
            af = 1.0 if factor <= 1 else math.sqrt(1 + math.log(factor) / math.log(float(orig)))
        sf, lf = rs["short_factor"], rs["long_factor"]
        if len(sf) != rot // 2 or len(lf) != rot // 2:
            sys.exit("error: longrope short_factor / long_factor must have %d values" % (rot // 2))
        return "rope.long", np.array([float(orig), float(af) ** 2] + list(map(float, sf)) + list(map(float, lf)), np.float32)
    return None


def build_cfg(cfg):
    t = cfg.get("text_config", cfg)
    g = lambda k, d=0: t.get(k, d) if t.get(k) is not None else d
    rp = t.get("rope_parameters") or {}
    hd = t.get("head_dim") or t["hidden_size"] // t["num_attention_heads"]
    gem = is_gemma4(cfg)
    if gem and (t.get("enable_moe_block") or t.get("num_experts")):
        sys.exit("error: Gemma 4 with a mixture-of-experts block (26B-A4B) is not supported; the dense models (E2B, E4B, 12B, 31B) are")
    llama = is_llama(cfg) or gem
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
        t["hidden_size"], t["num_hidden_layers"], t["vocab_size"], t["num_attention_heads"], t.get("num_key_value_heads") or t["num_attention_heads"],
        hd, int(hd * prf),
        g("linear_num_key_heads"), g("linear_num_value_heads"), g("linear_key_head_dim"), g("linear_value_head_dim"),
        g("linear_conv_kernel_dim"),
        experts, g("num_experts_per_tok") if experts else 0, g("moe_intermediate_size") if experts else 0,
        (g("shared_expert_intermediate_size") or g("n_shared_experts") * g("moe_intermediate_size")) if experts else 0,
        g("hc_count", 1), g("hc_lowrank"),
        (ple_ids[0] - 1) if ple_ids else -1, (g("ple_embed_dim") or t["hidden_size"]) if ple_ids else 0, g("ngram_size", 3),
        g("heads_per_ngram", 8), g("ple_conv_kernel_size", 4), eos if eos is not None else 0,
        g("indexer_n_heads"), g("indexer_head_dim"), g("indexer_budget"), g("indexer_compress_ratio"),
        1 if gate == "sigmoid" else 0, 1 if t.get("norm_topk_prob", True) else 0,
        g("intermediate_size") if (minicpm or llama or not experts) else 0,   # MiniCPM5: its first layer is dense
        sec[0], sec[1], sec[2],
        0,                                      # MTP layers: filled in when the tensors are found
        4 if llama else 2 if minicpm else 0 if "qwen4" in mt else 1,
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
    if gem:     # Gemma 4: layer type 2 = sliding window (C_WINDOW), 1 = global attention; the last layer is always global
        lt = [1 if x == "full_attention" else 2 for x in (t.get("layer_types") or ["sliding_attention"] * 5 + ["full_attention"])]
        n_l = t["num_hidden_layers"]
        if not t.get("layer_types"):
            lt = [2 if (i + 1) % 6 else 1 for i in range(n_l)]
        lt[-1] = 1
    elif llama:   # Mistral's sliding-window attention (v0.1: 4096): every layer sees only the last sliding_window positions (layer type 2, window in C_WINDOW).
        sw = t.get("sliding_window") if t.get("model_type", cfg.get("model_type")) == "mistral" else None   # like transformers: the "llama" model ignores it
        lt = [2 if sw else 1] * t["num_hidden_layers"]
    rs = rp or t.get("rope_scaling") or {}
    theta = float(rs.get("rope_theta", t.get("rope_theta", 10000.0 if llama else 1e7)))
    if gem:   # slots 57..61 reuse the Inkling-2 ones (model.h: C_G_*): flags, soft-cap * 1000, per-layer input width, shared KV layers
        theta = float(rp["sliding_attention"]["rope_theta"])
        while len(vals) < 64:
            vals.append(0)
        vals[57] = (1 if t.get("attention_k_eq_v") else 0) | 2 | (4 if t.get("use_double_wide_mlp") else 0)
        vals[58] = int(round(float(t.get("final_logit_softcapping") or 0) * 1000))
        vals[59] = int(t.get("hidden_size_per_layer_input") or 0)
        vals[61] = int(t.get("num_kv_shared_layers") or 0)
    return t, vals, lt, float(t.get("rms_norm_eps", 1e-6)), theta


# ----------------------------------------------------------------------------- tokenizer
def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, map(chr, cs)))


def gpt2_rules(tj):
    """ByteLevel pre-tokenizer with its built-in GPT-2 regex (no Split step with an explicit pattern)."""
    pre = tj.get("pre_tokenizer") or {}
    steps = (pre.get("pretokenizers") or []) if pre.get("type") == "Sequence" else [pre]
    if any(s.get("type") == "Split" for s in steps):
        return False
    return any(s.get("type") == "ByteLevel" and s.get("use_regex", True) for s in steps)


def spm_kind(tj):
    """SentencePiece-style BPE (Llama 2, TinyLlama, Mistral): returns None, or the dummy-space rule: 1 = a space in front of every text
    (a Prepend normalizer: Llama 2), 2 = only in front of the first text of a prompt (Metaspace, prepend_scheme first: Mistral v0.3), 3 = no dummy space."""
    mdl = tj.get("model") or {}
    pre, norm = json.dumps(tj.get("pre_tokenizer") or {}), json.dumps(tj.get("normalizer") or {})
    if mdl.get("type", "BPE") != "BPE" or not (mdl.get("byte_fallback") or "Metaspace" in pre or "\u2581" in norm):
        return None
    if "Metaspace" in pre:
        scheme = (tj.get("pre_tokenizer") or {}).get("prepend_scheme", "always")
        if "Sequence" in pre and "Metaspace" in pre:
            for s in (tj["pre_tokenizer"].get("pretokenizers") or []):
                if s.get("type") == "Metaspace":
                    scheme = s.get("prepend_scheme", "always")
        return {"always": 1, "first": 2, "never": 3}.get(scheme, 1)
    return 1 if '"Prepend"' in norm else 3


def spm_blob(tj):
    """The tokenizer section for a SentencePiece-style BPE: tokens as UTF-8 bytes with the vocabulary's "\u2581" written as a space (so text and
    tokens share bytes), <0xXX> byte tokens kept as written (the engine finds them by name), merges as pairs of ids."""
    vocab = tj["model"]["vocab"]
    added = tj.get("added_tokens", [])
    n = max(max(vocab.values()), max([a["id"] for a in added] or [0])) + 1
    toks = [b""] * n
    for s, i in vocab.items():
        toks[i] = s.encode("utf-8") if re.fullmatch(r"<0x[0-9A-F]{2}>", s) else s.replace("\u2581", " ").encode("utf-8")
    special = []
    for a in added:
        toks[a["id"]] = a["content"].encode("utf-8")
        if a.get("special", True):
            special.append(a["id"])
    out = [struct.pack("<I", n)]
    for b in toks:
        out.append(struct.pack("<H", len(b)) + b)
    pairs = []
    for mg in tj["model"]["merges"]:
        a, b = mg.split(" ", 1) if isinstance(mg, str) else mg
        pairs.append(struct.pack("<II", vocab[a], vocab[b]))
    out.append(struct.pack("<I", len(pairs)))
    out += pairs
    out.append(struct.pack("<I", len(special)))
    out += [struct.pack("<I", i) for i in special]
    out.append(struct.pack("<I", 128 | (spm_kind(tj) % 4) << 8 if spm_kind(tj) != 3 else 128))
    return b"".join(out)


def tokenizer_blob(path):
    tj = json.load(open(path, encoding="utf-8"))
    if spm_kind(tj) is not None:
        return spm_blob(tj)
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
    steps = (tj.get("pre_tokenizer") or {}).get("pretokenizers") or []
    first = ((steps[0].get("pattern") or {}).get("Regex") if steps and steps[0].get("type") == "Split" else "") or ""
    digits3 = first == "\\p{N}{1,3}"                              # MiniCPM5: a digit splitter first, then the word rules
    llama3 = not digits3 and "\\p{N}{1,3}" in pre              # Llama 3: one regex that has the numbers in it
    flags = (1 if tj["model"].get("ignore_merges") else 0) | (2 if nfc else 0) | (4 if digits3 else 0)
    if gpt2_rules(tj):   # GPT-2 regex (SmolLM, ...), every digit on its own if a Digits(individual_digits) step comes first
        flags |= 16 | (32 if '"individual_digits": true' in pre else 0)
    if llama3:
        flags |= 64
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
        self.add_chunks(name, qtype, shape, (data,))

    def add_chunks(self, name, qtype, shape, chunks):
        self.end = (self.end + 63) // 64 * 64
        self.f.seek(self.end)
        start = self.end
        for chunk in chunks:
            self.end += self.f.write(chunk)
        self.dir.append((name, qtype, shape, start, self.end - start))

    def write_engram_rows(self, row0, rb, data):
        self.f.seek(self.engram_off + row0 * rb)
        self.f.write(data)

    def finish(self, vals, lt, eps, theta, tok, magic=b"VKLLM001", required_graph=None):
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
        if required_graph is not None:
            hdr = required_graph(hdr)
            if len(hdr) > ENGRAM_ALIGN:
                raise ValueError("required graph header exceeds reserved space")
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


# ----------------------------------------------------------------------------- LoRA adapters
LORA_KEY = re.compile(r"^(?:base_model\.model\.)?(.*)\.lora_([AB])(?:\.\w+)?(?:\.weight)?$")


def load_lora(path, alpha=None, into=None):
    """Reads a PEFT-style LoRA adapter (safetensors with <module>.lora_A / <module>.lora_B, optionally with a
    "base_model.model." prefix and a ".weight" / ".default.weight" suffix). Returns (and extends) {weight name as in the .vklm
    file: [(A [r, in], B [out, r], scale), ...]} with scale = alpha / r (peft's merge_and_unload).
    alpha: --lora-alpha, else lora_alpha of an adapter_config.json next to the file, else "alpha" of the file's metadata, else r."""
    into = {} if into is None else into
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        meta = json.loads(f.read(n)).get("__metadata__") or {}
    h, base = read_header(path)
    cfg_path = os.path.join(os.path.dirname(os.path.abspath(path)), "adapter_config.json")
    cfg = json.load(open(cfg_path, encoding="utf-8")) if os.path.exists(cfg_path) else {}
    if cfg.get("use_dora"):
        sys.exit("error: DoRA adapters are not supported (%s)" % path)
    if cfg.get("alpha_pattern") or cfg.get("rank_pattern"):
        sys.exit("error: adapters with alpha_pattern / rank_pattern are not supported (%s)" % path)
    src = "--lora-alpha"
    if alpha is None and cfg.get("lora_alpha") is not None:
        alpha, src = float(cfg["lora_alpha"]), "adapter_config.json"
    if alpha is None:
        for k in ("alpha", "lora_alpha"):
            if meta.get(k) is not None:
                alpha, src = float(meta[k]), "file metadata"
                break
    pairs = {}
    for k, info in h.items():
        m = LORA_KEY.match(k)
        if not m:
            sys.exit("error: unexpected tensor in the adapter %s: %s (only lora_A / lora_B of linear layers are supported)" % (path, k))
        pairs.setdefault(normalize(m.group(1)) + ".weight", {})[m.group(2)] = load_tensor(path, base, info)
    ranks = set()
    for name, ab in sorted(pairs.items()):
        if set(ab) != {"A", "B"}:
            sys.exit("error: the adapter has only lora_%s for %s" % ("/".join(ab), name))
        A, B = ab["A"], ab["B"]
        if A.ndim != 2 or B.ndim != 2 or A.shape[0] != B.shape[1]:
            sys.exit("error: inconsistent LoRA shapes for %s: A %s, B %s" % (name, A.shape, B.shape))
        r = A.shape[0]; ranks.add(r)
        a = float(alpha) if alpha is not None else float(r)
        scale = a / math.sqrt(r) if cfg.get("use_rslora") else a / r
        into.setdefault(name, []).append((A.astype(np.float32, copy=False), B.astype(np.float32, copy=False), scale))
    if alpha is None:
        src = "defaults to r"
    print("LoRA adapter %s: %d modules, r=%s, alpha=%s (%s), scale %s" % (
        os.path.basename(path), len(pairs), "/".join(map(str, sorted(ranks))), "r" if alpha is None else "%g" % alpha, src,
        "/".join(sorted({"%g" % v[0][2] for v in into.values()}))), flush=True)
    return into


def lora_check(name, mods, shape):
    for A, B, _ in mods:
        if tuple(shape) != (B.shape[0], A.shape[1]):
            sys.exit("error: LoRA %s x %s does not fit %s %s" % (B.shape, A.shape, name, tuple(shape)))


def lora_delta(mods, rows=None):
    """sum of scale * B A over the adapters of one tensor (rows = (r0, r1): only those output rows)."""
    d = None
    for A, B, s in mods:
        t = np.float32(s) * ((B if rows is None else B[rows[0]:rows[1]]) @ A)
        d = t if d is None else d + t
    return d


def lora_unmatched(lora, used, allow):
    left = sorted(set(lora) - set(used))
    if left:
        msg = "%d LoRA modules matched no weight, e.g. %s" % (len(left), ", ".join(left[:3]))
        if not allow:
            sys.exit("error: " + msg + " (--lora-allow-unmatched skips them)")
        print("warning: " + msg + "; skipped", flush=True)


# ----------------------------------------------------------------------------- SoloSpec sidecar
# A small file next to the model that turns the model into its own draft-and-verify pair:
# the LoRA adapters are applied on the fly during the draft pass, the base model checks the
# guesses in one batched forward, and whatever is wrong is undone - the output stays the
# model's own. Written by --solospec-adapter, read by src/model.c (setting: solospec).
#
# File layout (little-endian):
#   "<8sIIIIff"   magic "SLSPEC1\0", version = 1, flags, rank, n_mods, alpha, scale
#                 flags bit0: the A matrices are stored as the engine's q8 rows (QB = 32 block
#                             scales then int8, row by row; the B matrices stay fp16 - rank need
#                             not be a multiple of 32); bit1: a litetree/ learned head follows
#   "16i"         fingerprint: 16 cfg values of the .vklm this sidecar belongs to (src/model.h's
#                 C_* order: hidden, layers, vocab, heads, kv_heads, head_dim, inter, experts,
#                 topk, moe_inter, shared_inter, norm_topk, router, out_gate_sigmoid, family,
#                 ink_passes). The engine refuses a sidecar whose fingerprint differs.
#   n_mods x "<96sIII"   target module map: weight name (as in the .vklm directory: layer.N...),
#                        rows out, cols in, byte offset of the matrices in the data section
#   data         per module: A (rank x cols in), then B (rows out x rank); fp16, or A as q8 rows
#   with bit1:    "<I" len(cfg) + litetree/config.json bytes, "<I" len(weights) + head.safetensors bytes
SOLOSPEC_MAGIC = b"SLSPEC1\0"
SOLOSPEC_VERSION = 1
SOLOSPEC_FP_KEYS = (0, 1, 2, 3, 4, 5, 30, 12, 13, 14, 15, 29, 50, 28, 35, 57)   # cfg indices (C_* enum order)
SOLOSPEC_Q8 = 1
SOLOSPEC_HAS_HEAD = 2


def solospec_encode(x, q8):
    """A / B of one module as sidecar bytes: fp16, or A as the engine's q8 rows (QB-block scales + int8)."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    if not q8:
        return x.astype(np.float16).tobytes()
    rows, cols = x.shape
    if cols % QB:
        sys.exit("error: --solospec-q8 needs matrices whose column count is a multiple of %d (%s has %d)" % (QB, "A", cols))
    b = x.reshape(rows, cols // QB, QB)
    d = (np.abs(b).max(-1) / 127.0).astype(np.float16)
    df = d.astype(np.float32)[..., None]
    q = np.clip(np.rint(np.divide(b, df, out=np.zeros_like(b, dtype=np.float32), where=df > 0)), -127, 127).astype(np.int8)
    return np.concatenate([d.view(np.uint8).reshape(rows, -1), q.reshape(rows, cols).view(np.uint8)], axis=1).tobytes()


def write_solospec(path, adapter_dir, cfg_vals, q8):
    """Writes a SoloSpec draft sidecar from a PEFT adapter directory (adapter_config.json +
    adapter_model.safetensors + optional litetree/), for the model converted as cfg_vals."""
    apath = os.path.join(adapter_dir, "adapter_model.safetensors")
    if not os.path.isfile(apath):
        sys.exit("error: %s has no adapter_model.safetensors" % adapter_dir)
    cfgp = os.path.join(adapter_dir, "adapter_config.json")
    cfg = json.load(open(cfgp, encoding="utf-8")) if os.path.isfile(cfgp) else {}
    if cfg.get("peft_type", "").upper() != "LORA":
        sys.exit("error: %s is not a PEFT LoRA adapter (peft_type %r)" % (adapter_dir, cfg.get("peft_type")))
    lora = {}
    load_lora(apath, None, lora)
    if not lora:
        sys.exit("error: %s holds no LoRA modules" % apath)
    rank = sorted({ab[0].shape[0] for mods in lora.values() for ab in mods})
    if len(rank) != 1:
        sys.exit("error: the adapter mixes ranks %r; one rank per sidecar" % rank)
    rank = rank[0]
    alpha = cfg.get("lora_alpha", float(rank))
    scale = alpha / math.sqrt(rank) if cfg.get("use_rslora") else alpha / rank
    fp = [int(cfg_vals[i]) if i < len(cfg_vals) and cfg_vals[i] is not None else 0 for i in SOLOSPEC_FP_KEYS]
    head_cfg = head_w = b""
    ltd = os.path.join(adapter_dir, "litetree")
    if os.path.isdir(ltd):
        hc, hw = os.path.join(ltd, "config.json"), os.path.join(ltd, "head.safetensors")
        if os.path.isfile(hc) and os.path.isfile(hw):
            head_cfg, head_w = open(hc, "rb").read(), open(hw, "rb").read()
        else:
            sys.exit("error: %s has a litetree/ folder without config.json + head.safetensors" % adapter_dir)
    names = sorted(lora)
    table, data = [], []
    for nm in names:
        A = lora[nm][0][0]; B = lora[nm][0][1]
        if A.shape[0] != rank or A.shape[0] != B.shape[1]:
            sys.exit("error: inconsistent LoRA shapes for %s: A %s, B %s" % (nm, A.shape, B.shape))
        blobs = solospec_encode(A, q8) + solospec_encode(B, False)
        table.append((nm, int(B.shape[0]), int(A.shape[1]), len(b"".join(data))))
        data.append(blobs)
    flags = SOLOSPEC_Q8 * q8 + SOLOSPEC_HAS_HEAD * bool(head_w)
    with open(path, "wb") as f:
        f.write(struct.pack("<8sIIIIff", SOLOSPEC_MAGIC, SOLOSPEC_VERSION, flags, rank, len(names), float(alpha), float(scale)))
        f.write(struct.pack("<16i", *fp))
        for nm, ro, cin, off in table:
            f.write(struct.pack("<96sIII", nm.encode()[:95], ro, cin, off))
        for blob in data:
            f.write(blob)
        if head_w:
            f.write(struct.pack("<I", len(head_cfg))); f.write(head_cfg)
            f.write(struct.pack("<I", len(head_w))); f.write(head_w)
    print("solospec: %d modules, rank %d, scale %.3f%s" % (len(names), rank, scale, " (litetree head)" if head_w else ""), flush=True)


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
        self.tok_path = tok_path
        self.default_system = None
        self.gemma = is_gemma4(cfg)
        self.rope_g = None
        if self.gemma:
            llama_tokenizer_check(tok_path)
            sl, gl = gemma_rope(self.t)
            self.rope = (sl, 1.0); self.rope_g = gl; self.rope_extra = None
        elif is_llama(cfg):
            llama_tokenizer_check(tok_path)
            self.rope = rope_table(self.t, self.vals[6], self.theta)
            self.rope_extra = rope_extra(self.t, self.vals[6], self.theta)
        else:
            self.rope = self.rope_extra = None
        self.tok = tokenizer_blob(tok_path)
        self.pending = {}  # per-expert tensors waiting to be fused (layer -> dict)
        self.seen = set()
        self.has_vision = self.has_mtp = False
        self.tied = bool(cfg.get("tie_word_embeddings", self.t.get("tie_word_embeddings", False)))
        self.jev = None                      # JEV decision head (see load_jev)
        self.lora = {}; self.lora_used = set()   # {weight name: [(A, B, scale)]} (see load_lora)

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
            load_lora(ap, None, self.lora)   # adapter_config.json next to it gives r / alpha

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
            if q == "q3" and shape[-1] % 256:   # q3 needs whole groups of 8 blocks (256 weights)
                print("note: %s is %d wide (not a multiple of 256), stored as q4 instead of q3" % (name, shape[-1]), flush=True)
                q = "q4"
        qt = {"q4": T_Q4, "q8": T_Q8, "f32": T_F32, "f16": T_F16, "kf4": T_KF4, "q3": T_Q3}[q]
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
        if self.gemma and not re.match(r"(layers\.\d+\.|embed_tokens(_per_layer)?\.|per_layer_|norm\.weight|lm_head\.)", name):
            return True   # Gemma 4: the vision / audio towers and their embedders (text path only)
        if self.gemma and self.vals[59] == 0 and name.startswith(("embed_tokens_per_layer", "per_layer_")):
            return True
        m = re.match(r"layers\.(\d+)\.self_attn\.(k_proj|v_proj|k_norm)\.", name) if self.gemma else None
        if m and self.vals[61] and int(m.group(1)) >= self.vals[1] - self.vals[61]:
            return True   # layers that share the key / value cache of an earlier layer never use their own (the checkpoint still has them)
        if name.endswith("rotary_emb.inv_freq"):   # old Llama checkpoints store the table; the engine computes it
            return True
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
        if self.gemma:   # the engine's names: post_attention_layernorm is the norm in front of the MLP
            name = name.replace("post_attention_layernorm.weight", "post_attn_out_norm.weight").replace(
                "pre_feedforward_layernorm.weight", "post_attention_layernorm.weight").replace("post_feedforward_layernorm.weight", "post_ffn_out_norm.weight")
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
                if name in self.lora:
                    lora_check(name, self.lora[name], shape)
                    x = x + lora_delta(self.lora[name], (r, min(shape[0], r + step)))
                    self.lora_used.add(name)
                chunks.append(encode(x.reshape(-1, shape[-1]), qt))
            self.w.add(name, qt, shape, b"".join(chunks))
            self.seen.add(name)
            return
        x = load_tensor(path, base, info)
        if name in self.lora:   # W + alpha/r * B A  (what peft's merge_and_unload does)
            lora_check(name, self.lora[name], x.shape)
            x = x + lora_delta(self.lora[name])
            self.lora_used.add(name)
        if self.vals[35] in (2, 4) and (name.endswith("norm.weight") if self.gemma else (name.endswith("layernorm.weight") or name == "norm.weight")):
            x = x - 1.0   # MiniCPM5 / Llama / Gemma norms multiply by w; the engine multiplies by 1 + w (Qwen)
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

    def finish(self, required_graph=None):
        if self.pending:
            sys.exit("error: incomplete expert tensors: %s" % list(self.pending))
        if self.lora:
            lora_unmatched(self.lora, self.lora_used, self.args.lora_allow_unmatched)
            print("LoRA: %d modules merged" % len(self.lora_used), flush=True)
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
        if self.default_system:   # the chat template's own system prompt: one byte per i64
            b = np.frombuffer(self.default_system.encode("utf-8"), np.uint8).astype(np.int64)
            self.w.add("chat.default_system", T_I64, b.shape, b.tobytes())
        if self.rope_extra is not None:   # RoPE types that depend on the sequence length
            self.w.add(self.rope_extra[0], T_F32, self.rope_extra[1].shape, self.rope_extra[1].tobytes())
        if self.rope_g is not None:   # Gemma 4: the global layers' table
            self.w.add("rope.inv_freq_g", T_F32, self.rope_g.shape, self.rope_g.tobytes())
        if self.rope is not None:   # scaled RoPE: the table itself (+ the attention-score multiplier as its last value)
            tab = np.concatenate([self.rope[0], np.array([self.rope[1]], np.float32)]).astype(np.float32)
            self.w.add("rope.inv_freq", T_F32, tab.shape, tab.tobytes())
        self.w.finish(self.vals, self.lt, self.eps, self.theta, self.tok, required_graph=required_graph)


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
    if args.no_mtp or conv.vals[35] in (2, 4):   # MiniCPM5 and Llama models have no such layer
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


def set_chat(conv, cfg, template):
    """Chat settings of the file; returns the thinking default for slot 49."""
    if not (is_llama(cfg) or is_gemma4(cfg)):
        return thinking_default(template)
    flags, bos = llama_chat(cfg, template, conv.tok_path)
    while len(conv.vals) < 64:
        conv.vals.append(0)
    conv.vals[55], conv.vals[56] = flags, bos   # C_CHAT, C_BOS
    if 2 in conv.lt:
        conv.vals[60] = int(conv.t["sliding_window"])   # C_WINDOW
    conv.default_system = default_system(template) if not flags & 1 else None
    return 0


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


def default_system(template):
    """The system prompt some ChatML templates add when the conversation has none (SmolLM2:
    {% if loop.first and messages[0]['role'] != 'system' %}{{ '<|im_start|>system\nYou are ...<|im_end|>\n' }}{% endif %}), or None."""
    m = re.search(r"messages\[0\]\['role'\] != 'system' ?%\}\{\{ ?'<\|im_start\|>system(?:\\n|\n)(.*?)<\|im_end\|>(?:\\n|\n)' ?\}\}", template)   # the \n may be an escape or a real newline
    return m.group(1).replace("\\n", "\n") if m else None


def chat_kind(template):
    """The [INST] / Zephyr templates of the SentencePiece-style models: 1 Mistral v0.3 ([INST] question[/INST] answer</s>), 2 Mistral v0.1 / v0.2
    ([INST] question [/INST]answer</s>), 3 Llama 2 (<s>[INST] <<SYS>> ... question [/INST] answer </s>), 4 Zephyr (TinyLlama: <|user|> ... </s>), else 0."""
    if "<|turn>" in template and "<turn|>" in template:   # Gemma 4: <|turn>user\n...<turn|>\n
        return 5
    if "<<SYS>>" in template:
        return 3
    if "[INST]" in template:
        return 2 if ("' [/INST]" in template or '" [/INST]' in template) else 1
    if "<|user|>" in template and "<|assistant|>" in template and "eos_token" in template:
        return 4
    return 0


def llama_chat(cfg, template, tok_path=None):
    """Chat template -> (C_CHAT flags, C_BOS id) for a LlamaForCausalLM-style model (see model.h). Without a template (a base model) the
    chat words are not used and only --raw works."""
    t = cfg.get("text_config", cfg)
    flags = 0
    kind = chat_kind(template)
    if kind:   # the [INST] / Zephyr family: style 3, the kind in bits 8..
        flags |= 3 | kind << 8
    elif "<|start_header_id|>" in template:
        flags |= 1
    elif not template or "<|im_start|>" not in template:
        flags |= 2   # no chat: --raw only
        print("warning: %s; vkllm writes only ChatML (<|im_start|>) and Llama-3 (<|start_header_id|>) prompts, so this model works with --raw only"
              % ("the model has no chat template (a base model?)" if not template else "its chat template is not ChatML or Llama-3"), flush=True)
    if "bos_token" in template:
        flags |= 4
    if "enable_thinking" in template:
        flags |= 8
    if "Cutting Knowledge Date" in template:
        flags |= 16
    if "strftime_now" in template:
        flags |= 32
    if '<function name="' in template and "<tool_response>" in template:   # MiniCPM5's tool format
        flags |= 128
    if "Given the following functions" in template and "tojson(indent=4)" in template:   # Llama 3.1+'s tool format
        flags |= 256
    bos = t.get("bos_token_id", cfg.get("bos_token_id"))
    bos = bos if isinstance(bos, int) else -1
    if tok_path and bos >= 0:   # does the tokenizer put BOS in front of every text? (a TemplateProcessing post-processor starting with it)
        pp = json.load(open(tok_path, encoding="utf-8")).get("post_processor") or {}
        for p in (pp.get("processors") or []) if pp.get("type") == "Sequence" else [pp]:
            single = p.get("single") or []
            if p.get("type") == "TemplateProcessing" and single and "SpecialToken" in single[0]:
                ids = (p.get("special_tokens") or {}).get(single[0]["SpecialToken"]["id"], {}).get("ids") or []
                if ids and ids[0] == bos:
                    flags |= 64
    return flags, bos


def llama_tokenizer_check(path):
    """The engine's byte-level BPE tokenizer has these pre-tokenizer rules: Qwen, MiniCPM5 / Llama-3 (numbers in groups of up to 3) and
    GPT-4o. Anything else would tokenize wrongly without any error, so stop here."""
    tj = json.load(open(path, encoding="utf-8"))
    pre = json.dumps(tj.get("pre_tokenizer") or {}).replace("\\\\", "\\")   # the regexes with single backslashes
    dec = json.dumps(tj.get("decoder") or {})
    mdl = tj.get("model") or {}
    if spm_kind(tj) is not None:   # SentencePiece-style BPE (Llama 2, TinyLlama, Mistral 7B)
        return
    if mdl.get("type", "BPE") != "BPE":
        sys.exit("error: this model's tokenizer is a %s model (Gemma, T5, ...), not BPE; vkllm has byte-level and SentencePiece-style BPE." % mdl.get("type"))
    if "ByteLevel" not in pre:
        sys.exit("error: unsupported tokenizer (its pre-tokenizer is not byte-level BPE)")
    if "\\p{N}{1,3}" not in pre and "\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]" not in pre and not gpt2_rules(tj):
        sys.exit("error: this tokenizer's pre-tokenizer rules are not implemented: it would split text differently from the original. "
                 "Supported: the Llama-3 / MiniCPM5 rules, the Qwen rules and the GPT-2 rules (SmolLM).")


def check_architecture(cfg, name):
    """Stop with a clear message before anything big is downloaded: the engine only has
    code for Qwen models that mix attention and Gated DeltaNet layers, and for MiniCPM5."""
    t = cfg.get("text_config", cfg)
    if "linear_num_key_heads" in t:
        return
    if is_gemma4(cfg):   # Gemma 4 (text path)
        if t.get("enable_moe_block") or t.get("num_experts"):
            sys.exit("error: %s has a mixture-of-experts block (Gemma 4 26B-A4B); only the dense Gemma 4 models are supported" % name)
        if t.get("hidden_activation", "gelu_pytorch_tanh") != "gelu_pytorch_tanh":
            sys.exit("error: unsupported Gemma 4 activation %r" % t.get("hidden_activation"))
        if t.get("use_bidirectional_attention") == "all":
            sys.exit("error: Gemma 4 with fully bidirectional attention is not supported")
        return
    if is_llama(cfg):   # LlamaForCausalLM: MiniCPM5-1B / 2B, Llama 3.x, Mistral, SmolLM, ...
        rs = t.get("rope_parameters") or t.get("rope_scaling") or {}
        typ = rs.get("rope_type") or rs.get("type") or "default"
        if typ not in ("default", "linear", "llama3", "yarn", "dynamic", "longrope"):
            sys.exit("error: %s uses rope_scaling %r, which is not supported (default, linear, llama3, yarn, dynamic and longrope are)" % (name, typ))
        if t.get("head_dim") and t["head_dim"] % 2:
            sys.exit("error: odd head size")
        return
    if "minicpm5" in cfg.get("model_type", "") + t.get("model_type", ""):   # MiniCPM5-15B-A2.5B
        return
    arch = ", ".join(cfg.get("architectures") or []) or "unknown"
    sys.exit("%s is not a Qwen3.5 / Qwen3.6 / Qwen4, MiniCPM5 or Llama-style (LlamaForCausalLM) model (model_type %s, architecture %s), so it cannot "
             "be made into a .vklm file. The models vkllm runs are listed in SUPPORTED_MODELS.md and under "
             "\"Which model?\" in docs/FULL_GUIDE.md." % (name, t.get("model_type", "unknown"), arch))


# ----------------------------------------------------------------------------- GGUF (Inkling-2)
def gguf_tokenizer_blob(g, vocab_n):
    """The tokenizer section from a GGUF byte-level BPE tokenizer (tokens in the GPT-2 byte/unicode alphabet)."""
    toks = g.array("tokenizer.ggml.tokens")[:vocab_n]
    types = g.array("tokenizer.ggml.token_type")[:vocab_n]
    merges = g.array("tokenizer.ggml.merges")
    dec = {v: k for k, v in bytes_to_unicode().items()}
    raw, special, ids = [], [], {}
    for i, (t, ty) in enumerate(zip(toks, types)):
        if int(ty) in (3, 4):     # control / user defined: the text as it is
            raw.append(t.encode("utf-8")); special.append(i)
        else:
            raw.append(bytes(dec[c] for c in t)); ids.setdefault(t, i)
    out = [struct.pack("<I", len(raw))]
    for b in raw:
        out.append(struct.pack("<H", len(b)) + b)
    pairs = []
    for mg in merges:
        a, b = mg.split(" ", 1)
        pairs.append(struct.pack("<II", ids[a], ids[b]))
    out.append(struct.pack("<I", len(pairs))); out += pairs
    out.append(struct.pack("<I", len(special))); out += [struct.pack("<I", i) for i in special]
    pre = g.kv.get("tokenizer.ggml.pre", "")
    if pre != "inkling2":
        sys.exit("error: unsupported tokenizer pre-tokenizer %r (the engine implements inkling2)" % pre)
    flags = 1 | 8     # ignore_merges, GPT-4o style pre-tokenizer
    out.append(struct.pack("<I", flags))
    return b"".join(out)


def convert_inkling2(args):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from gguf_read import MultiGGUF, NAMES, F32, F16, BF16, IQ4_NL
    t0 = time.time()
    g = MultiGGUF(args.gguf)   # auto-discovers a -00001-of-000NN.gguf shard set
    kv = g.kv
    if kv.get("general.architecture") != "inkling2_loop":
        sys.exit("error: %s is a %r model; only inkling2_loop GGUF files are supported" % (args.gguf, kv.get("general.architecture")))
    P = "inkling2_loop."
    heads, kvh = g.array(P + "attention.head_count"), g.array(P + "attention.kv_head_count") if (P + "attention.kv_head_count") in g.arrays else g.array(P + "attention.head_count_kv")
    if len(set(int(x) for x in heads)) != 1 or len(set(int(x) for x in kvh)) != 1:
        sys.exit("error: per-layer head counts differ; not supported")
    swa = [bool(x) for x in g.array(P + "attention.sliding_window_pattern")]
    NL = int(kv[P + "block_count"])
    V = int(kv[P + "vocab_size_unpadded"])
    vals = [0] * CFG_N
    vals[0] = int(kv[P + "embedding_length"]); vals[1] = NL; vals[2] = V
    vals[3] = int(heads[0]); vals[4] = int(kvh[0]); vals[5] = int(kv[P + "attention.key_length"])
    if int(kv[P + "attention.value_length"]) != vals[5] or int(kv[P + "attention.key_length_swa"]) != vals[5]:
        sys.exit("error: key/value lengths differ; not supported")
    vals[11] = int(kv[P + "shortconv.l_cache"])
    vals[12] = int(kv[P + "expert_count"]); vals[13] = int(kv[P + "expert_used_count"]); vals[14] = int(kv[P + "expert_feed_forward_length"])
    vals[16] = 1; vals[18] = -1; vals[20] = 3; vals[21] = 8; vals[22] = 4
    vals[23] = int(kv["tokenizer.ggml.eos_token_id"]); vals[29] = 1
    vals[35] = 3                       # FAMILY_INKLING2
    vals[50] = 1                       # sigmoid router + bias
    vals[51] = int(round(float(kv[P + "expert_weights_scale"]) * 10000))
    vals[55] = int(kv[P + "loop.start"]); vals[56] = int(kv[P + "loop.end"]); vals[57] = int(kv[P + "loop.count"])
    vals[58] = int(kv[P + "loop.gate_rank"]); vals[59] = int(kv[P + "attn_res.block_size"]); vals[60] = int(kv[P + "attention.sliding_window"])
    vals[61] = int(kv[P + "attention.relative_length"]); vals[62] = int(kv[P + "attention.relative_extent"]); vals[63] = int(kv[P + "attention.log_scale_floor"])
    if kv.get(P + "loop.varying"):
        sys.exit("error: variable-pass loops are not supported")
    lt = [0 if x else 1 for x in swa]  # 1 = global attention layer, 0 = sliding window
    eps = float(kv[P + "attention.layer_norm_rms_epsilon"])
    params = np.array([kv[P + "activation.situ_beta"], kv[P + "activation.situ_linear_beta"], kv[P + "attention.qk_clip"],
                       kv[P + "attention.relative_clip"], kv[P + "attention.log_scale_alpha"], kv.get(P + "final_logit_softcapping", 0.0), 1e-6, 0.0],
                      np.float32)
    qd = {"q4": T_Q4, "q8": T_Q8, "q3": T_Q3, "f32": T_F32, "iq4nl": T_IQ4NL, "kf4": T_KF4}
    q_dense, q_exp = qd[args.dense], qd[args.experts]
    fallback_noted = set()
    w = Writer(args.out, 0)
    w.add("ink.params", T_F32, params.shape, params.tobytes())
    names = {"token_embd.weight": "embed_tokens.weight", "token_embd_norm.weight": "embed_norm.weight", "output.weight": "lm_head.weight",
             "output_norm.weight": "norm.weight", "output_res_query.weight": "output_res_query.weight"}
    lay_map = {"ffn_gate_up_exps.weight": "mlp.experts.gate_up_proj", "ffn_down_exps.weight": "mlp.experts.down_proj",
               "ffn_gate_inp.weight": "mlp.gate.weight", "exp_probs_b.bias": "mlp.gate.e_score_correction_bias"}
    todo = []
    for n, t in g.tensors.items():
        m = re.match(r"blk\.(\d+)\.(.+)$", n) or re.match(r"(?:model\.)?layers\.(\d+)\.(.+)$", n)
        out = ("layers.%s.%s" % (m.group(1), lay_map.get(m.group(2), m.group(2)))) if m else names.get(n)
        if out is None:
            sys.exit("error: unexpected tensor " + n)
        todo.append((out, n, t))
    # embeddings and output head first (the engine reads them the most), then layer by layer
    todo.sort(key=lambda x: (x[0].startswith("layers."), [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", x[0])]))
    nq = 0
    for i, (out, n, t) in enumerate(todo):
        rows = V if n in ("token_embd.weight", "output.weight") else t.rows   # the padded vocabulary rows are dropped
        shape = list(t.shape)
        if n in ("token_embd.weight", "output.weight"):
            shape[0] = V
        if t.qtype in (F32, F16, BF16):
            data = np.ascontiguousarray(g.read(n, 0, rows), dtype=np.float32).tobytes()
            w.add(out, T_F32, shape, data)
            continue
        qt = q_exp if ".mlp.experts." in out else q_dense
        if qt == T_IQ4NL and t.qtype != IQ4_NL:   # only IQ4_NL tensors can be kept as they are
            if t.qtype not in fallback_noted:
                print("note: tensors stored as %s (%d) in the GGUF (e.g. %s) are converted to q8, not iq4nl" % (NAMES.get(t.qtype, "?"), t.qtype, n), flush=True)
                fallback_noted.add(t.qtype)
            qt = T_Q8
        if t.cols % QB:
            qt = T_F32
        if qt == T_Q3 and t.cols % 256:   # q3 needs whole groups of 8 blocks (256 weights)
            print("note: %s is %d wide (not a multiple of 256), stored as q4 instead of q3" % (out, t.cols), flush=True)
            qt = T_Q4
        if qt == T_IQ4NL:   # same 18-byte blocks as the GGUF [f16 scale][16 bytes]: scales first, then the nibbles (the Q4 layout)
            parts = []
            for r in range(0, rows, 1 << 16):
                b = g.raw(n, r, min(rows, r + (1 << 16))).reshape(-1, t.cols // QB, 18)
                nr = b.shape[0]
                parts.append(np.concatenate([b[..., 0:2].reshape(nr, -1), b[..., 2:18].reshape(nr, -1)], axis=1).tobytes())
            w.add(out, T_IQ4NL, shape, b"".join(parts))
            nq += 1
            continue
        step = max(1, (1 << 24) // t.cols)
        w.add(out, qt, shape, b"".join(encode(g.read(n, r, min(rows, r + step)), qt) for r in range(0, rows, step)))
        nq += 1
        if nq % 12 == 0:
            print("  %d / %d tensors (%s)" % (i + 1, len(todo), out), flush=True)
    w.finish(vals, lt, eps, 0.0, gguf_tokenizer_blob(g, V))
    print("done: %s (%.1f GB) in %.0f min" % (args.out, os.path.getsize(args.out) / 1e9, (time.time() - t0) / 60))


def convert_loopres(args):
    """Use the ordinary quantizer and directory, keeping the required graph attached."""
    import copy
    import tempfile
    from pathlib import Path

    cfg, tok, template, metadata, router, source = loopres.prepare(args, get_retry)
    out = Path(args.out).absolute()
    # Publish only a complete new file, never a temporary single-pass model.
    with tempfile.TemporaryDirectory(dir=str(out.parent), prefix=".vkllm-lr-") as tmp:
        stage = Path(tmp) / "graph.vklm"
        opts = copy.copy(args)
        opts.out, opts.no_mtp, opts.no_vision = str(stage), True, True
        conv = Converter(opts, cfg, tok)
        try:
            conv.vals[49] = set_chat(conv, cfg, template)
            path, offset, header = router
            for name in sorted(header):
                tensor = load_tensor(path, offset, header[name])
                conv.w.add(name, T_F32, tensor.shape, tensor.astype("<f4", copy=False).tobytes())
            for src in source:
                conv.process_file(src)
                if args.download and not args.keep:
                    remove_file(src)
            conv.finish(required_graph=lambda h: loopres.encode_header(h, metadata))
        finally:
            conv.w.f.close()
        os.link(stage, out)
    print(f"Wrote {out} (LR01, {metadata['schedule']['visits']} visits, experimental --loopres raw CPU only)")


def mlx_tensor_bytes(entry, dtype):
    path, base, info = entry
    start, end = info["data_offsets"]
    shape = info["shape"]
    if start < 0 or end - start != math.prod(shape) * np.dtype(dtype).itemsize or base + end > os.path.getsize(path):
        raise ValueError(f"invalid safetensors bounds in {path}")
    return np.memmap(path, dtype=dtype, mode="r", offset=base + start, shape=tuple(shape))


def write_mlx_affine(conv, name, weight, scale, bias):
    w, s, b = (entry[2] for entry in (weight, scale, bias))
    if len(w["shape"]) != 2:
        raise ValueError(f"{name} must be a packed matrix")
    rows, words = w["shape"]
    cols = words * 4
    groups = cols // 64
    if not rows or not cols or cols % 64 or any(
        p["dtype"] != "BF16" or p["shape"] != [rows, groups] for p in (s, b)
    ):
        raise ValueError(f"{name} requires BF16 affine parameters for every group of 64")
    codes = mlx_tensor_bytes(weight, "<u4").view("u1")
    scales = mlx_tensor_bytes(scale, "<u2")
    biases = mlx_tensor_bytes(bias, "<u2")
    shape = (rows, cols)
    if name.endswith((".in_proj_a.weight", ".in_proj_b.weight")):
        scale_f32 = (scales.astype("<u4") << 16).view("<f4")
        bias_f32 = (biases.astype("<u4") << 16).view("<f4")
        values = codes.reshape(rows, groups, 64) * scale_f32[..., None] + bias_f32[..., None]
        conv.w.add(name, T_F32, shape, values.astype("<f4", copy=False).tobytes())
    else:
        def chunks():
            step = max(1, (1 << 20) // cols)
            for r in range(0, rows, step):
                stop = min(r + step, rows)
                data = np.empty((stop - r, row_bytes(T_Q8A64, cols)), dtype="u1")
                pairs = data[:, :groups * 4].view("<u2").reshape(stop - r, groups, 2)
                pairs[..., 0] = scales[r:stop]
                pairs[..., 1] = biases[r:stop]
                data[:, groups * 4:] = codes[r:stop]
                yield data.tobytes()

        conv.w.add_chunks(name, T_Q8A64, shape, chunks())
    conv.seen.add(name)


def convert_mlx_affine(args):
    root = os.path.abspath(args.hf_dir)
    with open(os.path.join(root, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    quant = cfg.get("quantization", cfg.get("quantization_config"))
    if not isinstance(quant, dict) or quant != {"bits": 8, "group_size": 64, "mode": "affine"}:
        raise ValueError("expected uniform MLX affine 8-bit quantization with group_size 64")
    text = cfg.get("text_config", cfg)
    if text.get("model_type") not in ("qwen3_5", "qwen3_5_text") or text.get("num_experts"):
        raise ValueError("MLX affine import supports dense Qwen3.5 text weights")
    rope = text.get("rope_parameters") or text.get("rope_scaling") or {}
    if rope.get("rope_type", rope.get("type", "default")) != "default":
        raise ValueError("MLX affine import requires default Qwen3.5 RoPE")
    layer_types = text.get("layer_types") or []
    if (len(layer_types) != text["num_hidden_layers"]
            or any(layer not in ("full_attention", "linear_attention") for layer in layer_types)):
        raise ValueError("MLX affine import requires explicit Qwen3.5 attention layer types")
    cfg = {**cfg, "vision_config": {}}
    index = os.path.join(root, "model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index, encoding="utf-8") as f:
            shards = sorted(set(json.load(f)["weight_map"].values()))
    else:
        shards = ["model.safetensors"]
    entries = {}
    for shard in shards:
        if os.path.basename(shard) != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"invalid safetensors shard name {shard!r}")
        path = os.path.join(root, shard)
        hdr, base = read_header(path)
        for raw, info in hdr.items():
            name = normalize(raw.removeprefix("language_model."))
            if name.startswith(("vision_tower.", "visual.", "mtp.")):
                continue
            if name.startswith("lm_head.") and cfg.get("tie_word_embeddings", text.get("tie_word_embeddings", False)):
                continue
            if name in entries:
                raise ValueError(f"duplicate MLX text tensor {name}")
            entries[name] = path, base, info

    # The MLX converter already moves depthwise kernels to [channels, taps, 1]
    # and adds one to its gamma-only RMSNorms. The VKLLM text runtime uses
    # gamma-minus-one for those norms and uses raw gamma for delta output.
    width = text["linear_conv_kernel_dim"]
    if any(name.endswith(".conv1d.weight") and info["shape"][-2:] != [width, 1]
           for name, (_, _, info) in entries.items()):
        raise ValueError("expected sanitized MLX depthwise convolution layout")

    output = os.path.abspath(args.out)
    with tempfile.NamedTemporaryFile(dir=os.path.dirname(output), prefix=".mlx-", delete=False) as f:
        temporary = f.name
    conv = None
    try:
        args.out = temporary
        conv = Converter(args, cfg, args.tokenizer or os.path.join(root, "tokenizer.json"))
        dense_pilot_tokenizer(conv.tok, conv.vals[2])
        conv.vals[49] = set_chat(conv, cfg, read_template(lambda name: os.path.join(root, name)))
        while entries:
            name = next(iter(entries))
            if name.endswith((".scales", ".biases")):
                stem = name.rsplit(".", 1)[0]
                name = stem + ".weight"
                if name not in entries:
                    raise ValueError(f"orphan affine parameters for {stem}")
            entry = entries.pop(name)
            path, base, info = entry
            if info["dtype"] == "U32" and name.endswith(".weight"):
                stem = name.removesuffix(".weight")
                scale = entries.pop(stem + ".scales", None)
                bias = entries.pop(stem + ".biases", None)
                if scale is None or bias is None:
                    raise ValueError(f"missing affine parameters for {name}")
                write_mlx_affine(conv, name, entry, scale, bias)
                continue
            if info["dtype"] not in ("BF16", "F16", "F32"):
                raise ValueError(f"unsupported MLX text tensor {name} ({info['dtype']})")
            values = load_tensor(path, base, info)
            if name == "norm.weight" or name.endswith(("layernorm.weight", ".q_norm.weight", ".k_norm.weight")):
                values -= 1.0
            if name.endswith(".conv1d.weight"):
                values = values[..., 0]
            conv.w.add(name, T_F32, values.shape, values.astype("<f4", copy=False).tobytes())
            conv.seen.add(name)
        tensors = {entry[0]: entry for entry in conv.w.dir}
        dense_pilot_text_shapes(conv.w.f, conv.vals, conv.lt, tensors)
        conv.finish()
        os.replace(temporary, output)
        print(f"Wrote {output} (MLX affine 8-bit, text only)")
    finally:
        args.out = output
        if conv is not None:
            conv.w.f.close()
        if os.path.exists(temporary):
            os.unlink(temporary)


def main():
    if any(a == "--flashhead-dir" or a.startswith("--flashhead-dir=") for a in sys.argv[1:]):
        if __package__:
            from .flashhead import convert
        else:
            from flashhead import convert
        return convert(sys.argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", help="output .vklm model, or .vktxt legacy text package")
    ap.add_argument("--flashhead-dir", metavar="DIR", help="pack FlashHead Lite or Pro + Wav2Vec2 and the matching VAE (optional --fh-variant pro, --fh-f16)")
    ap.add_argument("--mlx-affine64", action="store_true", help="import local dense Qwen3.5 MLX affine-8 weights for text")
    ap.add_argument("--hf-dir", help="folder with config.json and *.safetensors")
    ap.add_argument("--loopres", action="store_true",
                    help="package a pinned LoopRes graph as text-only .vklm v6 (manual --loopres raw CPU)")
    ap.add_argument("--gguf", metavar="FILE", help="a llama.cpp GGUF file (Inkling-2-Mini); a -00001-of-000NN.gguf shard set is discovered automatically; see the top of this file")
    ap.add_argument("--download", metavar="REPO", help="download from Hugging Face, e.g. Qwen/Qwen4-35B-A3B")
    ap.add_argument("--tmp-dir", default="hf_download_tmp", help="where shards are downloaded (with --download)")
    ap.add_argument("--keep", action="store_true", help="keep downloaded shards")
    ap.add_argument("--tokenizer", help="tokenizer.json to use (default: from the model folder)")
    ap.add_argument("--experts", default="q4", choices=["q4", "q8", "f32", "iq4nl", "kf4"])
    ap.add_argument("--engram", default="q4", choices=["q4", "q8", "f32"])
    ap.add_argument("--dense", default="q8", choices=["q4", "q8", "q3", "f32", "iq4nl", "kf4"])
    ap.add_argument("--vision", default="f16", choices=["f16", "q8", "f32"], help="image encoder precision")
    ap.add_argument("--no-vision", action="store_true", help="leave out the image encoder")
    ap.add_argument("--no-mtp", action="store_true", help="leave out the multi-token-prediction layer")
    ap.add_argument("--mtp-from", metavar="SRC", help="take the multi-token-prediction layer from this repo or folder "
                    "(for models saved without it, e.g. by Heretic)")
    ap.add_argument("--jev", default="auto", choices=["auto", "on", "off"],
                    help="JEV decision model: pack head.safetensors + judge_config.json and merge the adapter/ LoRA (auto = if present)")
    ap.add_argument("--lora", metavar="FILE", action="append", default=[], help="merge this LoRA adapter (.safetensors with lora_A / lora_B) into the weights; repeatable")
    ap.add_argument("--lora-alpha", type=float, help="lora_alpha for --lora (default: adapter_config.json next to the file, else the file's metadata, else r)")
    ap.add_argument("--lora-allow-unmatched", action="store_true", help="only warn about adapter modules that match no weight")
    ap.add_argument("--draft-model", metavar="SRC", help="also convert a DFlash draft model (repo or folder) into <output>.draft")
    ap.add_argument("--draft-prec", default="q8", choices=["q4", "q8", "f32"], help="draft weight precision")
    ap.add_argument("--solospec-adapter", metavar="DIR", help="write a SoloSpec draft sidecar (<out>.solospec) from this PEFT adapter directory")
    ap.add_argument("--solospec-q8", action="store_true", help="store the sidecar A / B matrices as q8 rows instead of fp16")
    args = ap.parse_args()
    if args.mlx_affine64:
        if (not args.hf_dir or args.download or args.gguf or args.flashhead_dir or args.loopres
                or args.lora or args.lora_alpha is not None or args.mtp_from or args.draft_model
                or args.solospec_adapter or args.dense != "q8" or args.engram != "q4" or args.experts != "q4"
                or not args.out or not args.out.lower().endswith(".vklm")):
            ap.error("--mlx-affine64 requires --hf-dir and a .vklm output, with no weight overrides or sidecars")
        try:
            return convert_mlx_affine(args)
        except (KeyError, ValueError, OSError) as exc:
            ap.error(str(exc))
    if loopres.requested(args):
        try:
            return convert_loopres(args)
        except (ValueError, OSError, ImportError) as exc:
            ap.error(str(exc))
    if args.download or args.hf_dir:
        if __package__:
            from .text_pack import maybe_convert
        else:
            from text_pack import maybe_convert
        try:
            if maybe_convert(args, ap):
                return
        except (ValueError, OSError, ImportError) as exc:
            ap.error(str(exc))
    t0 = time.time()

    if "iq4nl" in (args.experts, args.dense) and not args.gguf:
        ap.error("iq4nl keeps llama.cpp's IQ4_NL weights as they are: it needs --gguf")
    if args.solospec_adapter and args.gguf:
        ap.error("--solospec-adapter writes a LoRA sidecar for the converted model; Inkling-2 GGUF conversions do not take it (yet)")
    if args.lora and (args.gguf or (args.draft_model and not args.download and not args.hf_dir)):
        ap.error("--lora merges into the original safetensors weights: use it with --hf-dir or --download (for a finished .vklm file use tools/requant.py --lora)")
    if args.lora_alpha is not None and not args.lora:
        ap.error("--lora-alpha needs --lora")
    if args.gguf:
        convert_inkling2(args)
        return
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
        for p in args.lora:
            load_lora(p, args.lora_alpha, conv.lora)
        conv.vals[49] = set_chat(conv, cfg, read_template(get))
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
        for p in args.lora:
            load_lora(p, args.lora_alpha, conv.lora)
        has_jev = all(os.path.exists(os.path.join(d, f)) for f in ("head.safetensors", "judge_config.json"))
        if args.jev == "on" and not has_jev:
            ap.error("--jev on: head.safetensors / judge_config.json not found in " + d)
        if args.jev != "off" and has_jev:
            conv.load_jev(d)
        conv.vals[49] = set_chat(conv, cfg, read_template(lambda fn: os.path.join(d, fn)))
        for i, fn in enumerate(files):
            print("[%d/%d] converting %s" % (i + 1, len(files), fn), flush=True)
            conv.process_file(os.path.join(d, fn))
        add_mtp(conv, args)
        conv.finish()
        if args.draft_model:
            convert_draft(args.draft_model, args.out + ".draft", args.draft_prec, target_cfg=cfg,
                          tmp_dir=args.tmp_dir, keep=args.keep)
    if args.solospec_adapter:
        sidecar = args.out[:-5] + ".solospec" if args.out.endswith(".vklm") else args.out + ".solospec"
        print("solospec sidecar: %s" % sidecar)
    print("done: %s (%.1f GB) in %.0f min" % (args.out, os.path.getsize(args.out) / 1e9, (time.time() - t0) / 60))


if __name__ == "__main__":
    main()
