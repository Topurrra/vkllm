"""Change the precision of a .vklm model file you already have, without downloading the
original weights again. Typical use: make a smaller, faster 4-bit version of a model that
was converted with the default 8-bit settings.

    python tools\\requant.py qwen3.5-4b.vklm qwen3.5-4b-q4.vklm --dense q4

Options (only the parts you name are changed; everything else is copied as it is):
  --dense   q4|kf4|q8|q3   dense weights (in a dense model like Qwen3.5-4B: nearly all of them); kf4 = 16-level
                    normal/k-means 4-bit grid (supported on both CPU AVX-VNNI repack and Vulkan Tensor Cores);
                    q3 = the asymmetric 3-bit blocks of --experts q3, used only where the width is a multiple of 256 (else q4)
  --protect-sensitive   keep sensitive MoE routing/gating, HyperConnection mixers, conv/recurrent/PLE projections,
                    norms, MTP input fusion projections and small (<512K element) 2D dense tensors at their original precision
  --keep-head       keep lm_head and token embedding tensors at their original precision
  --experts q4|q8|q3|q2|iq2_mix   the experts of a MoE model (Qwen3.5-35B-A3B, Qwen4). q3 / q2 are asymmetric 3- / 2-bit
                    blocks (3.5 / 2.5 bits per weight with 8-bit block scales, see src/kernels.h); iq2_mix = q2 for
                    gate_up, q3 for down, and the first and last 2 layers stay as they are (Q4)
  --imatrix FILE    importance of each expert input channel (made by  vkllm --imatrix-out FILE --imatrix-file TEXT):
                    the q3 / q2 rounding then minimizes the error that the experts' real inputs see
  --engram  q4|q8   Qwen4's n-gram table
  --lora FILE       merge a LoRA adapter (PEFT-style .safetensors with lora_A / lora_B; repeatable) into the dense weights it
                    names: each matched tensor is dequantized, gets W + (alpha / r) * B A and is encoded again (at the precision
                    the file has, or the one --dense asks for); everything else is copied byte for byte, so it takes seconds.
                    From an 8-bit file the result is within ~0.6% of merging into the original BF16 weights; from a 4-bit
                    file the matched weights are rounded twice (merge into the 8-bit file, then use --dense q4 in the same run)
  --lora-alpha X    lora_alpha (default: adapter_config.json next to the adapter, else the adapter file's metadata, else r)
  --lora-allow-unmatched   only warn about adapter modules that match no tensor (default: stop with an error)
  --columns         also store each layer's big projections column by column, for input
                    skipping (skip_inputs in vkllm.ini; dense models only). The file gets
                    ~65% bigger. Make it from the 8-bit file: from a 4-bit one the weights
                    are rounded twice.

    python tools\\requant.py qwen3.5-4b.vklm qwen3.5-4b-skip.vklm --dense q4 --columns
    python tools\\requant.py qwen4-35b.vklm qwen4-tuned-q4.vklm --lora adapter.safetensors --lora-alpha 32 --dense q4

Going from 8-bit to 4-bit gives almost the same result as converting the original weights
to 4-bit directly (8-bit is within ~0.6% of the original). Going from 4-bit back to 8-bit
makes the file bigger but cannot bring back the lost precision.
"""
import argparse, hashlib, json, os, re, struct, sys, tempfile, time
from dataclasses import dataclass
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert as C  # noqa: E402
from package_identity import identify, require_operation

QNAMES = {"q4": C.T_Q4, "q8": C.T_Q8, "q3": C.T_Q3, "q2": C.T_Q2A, "kf4": C.T_KF4}
EXPERT_CHOICES = list(QNAMES) + ["iq2_mix"]
TNAMES = {C.T_F32: "f32", C.T_Q8: "q8", C.T_Q4: "q4", C.T_I64: "i64", C.T_F16: "f16", C.T_Q3: "q3", C.T_Q2A: "q2", C.T_KF4: "kf4",
          C.T_RP_Q8: "rp_q8", C.T_RP_Q4: "rp_q4", C.T_RP_KF4: "rp_kf4"}
RP_BASE = {C.T_RP_Q8: C.T_Q8, C.T_RP_Q4: C.T_Q4, C.T_RP_KF4: C.T_KF4}


def dequant(raw, qtype, cols):
    """Rows of the engine's 8/4-bit format -> float32 [rows, cols]."""
    if qtype in RP_BASE:
        raw = C.unrepack_raw(raw, qtype, cols)
        qtype = RP_BASE[qtype]
    nb = cols // C.QB
    rb = C.row_bytes(qtype, cols)
    a = np.frombuffer(raw, dtype=np.uint8).reshape(-1, rb)
    if qtype in (C.T_Q3, C.T_Q2A):
        return dequant_asym(a, qtype, cols)
    d = a[:, :nb * 2].copy().view(np.float16).astype(np.float32)          # [rows, nb]
    q = a[:, nb * 2:]
    if qtype == C.T_Q8:
        v = q.view(np.int8).reshape(-1, nb, C.QB).astype(np.float32)
    elif qtype == C.T_KF4:
        p = q.reshape(-1, nb, C.QB // 2)
        v = np.array(C.KF4_VALUES, np.float32)[np.concatenate([(p & 0xF), (p >> 4)], axis=-1)]
    else:
        p = q.reshape(-1, nb, C.QB // 2)
        v = np.concatenate([(p & 0xF), (p >> 4)], axis=-1).astype(np.float32) - 8.0
    return (v * d[..., None]).reshape(-1, cols)


def dequant_asym(a, qtype, cols):
    """Rows of the Q3 / Q2A format -> float32 [rows, cols] (the inverse of convert.quant_asym)."""
    rows, nb = a.shape[0], cols // C.QB
    head = a[:, :4].copy().view(np.float16).astype(np.float32)             # [rows, 2]
    d = head[:, :1] * a[:, 4:4 + nb]
    m = head[:, 1:2] * a[:, 4 + nb:4 + 2 * nb]
    G = 96 if qtype == C.T_Q3 else 64
    g = a[:, 4 + 2 * nb:].reshape(rows, nb // 8, G)
    q = np.zeros((rows, nb // 8, 8, C.QB), np.uint8)
    for v in range(8):
        h, i = v & 1, v >> 1
        code = (g[..., 32 * h:32 * h + 32] >> (2 * i)) & 3
        if qtype == C.T_Q3:
            code = code | (((g[..., 64:96] >> v) & 1) << 2)
        j0 = 16 * h + 4 * i
        q[..., j0:j0 + 4] = code.reshape(rows, nb // 8, 8, 4)
    v = q.reshape(rows, nb, C.QB).astype(np.float32)
    return (v * d[..., None] - m[..., None]).reshape(rows, cols)


def load_imatrix(path):
    """vkllm --imatrix-out file -> (counts [NL, E], sum of squared gate/up inputs [NL, E, D], of down inputs [NL, E, MI])."""
    with open(path, "rb") as f:
        if f.read(8) != b"QIMAT01\0":
            sys.exit("%s is not an imatrix file" % path)
        NL, E, D, MI = struct.unpack("<4i", f.read(16))
        cnt = np.zeros((NL, E), np.int64); gu = np.zeros((NL, E, D), np.float32); dn = np.zeros((NL, E, MI), np.float32)
        for l in range(NL):
            for e in range(E):
                cnt[l, e] = struct.unpack("<q", f.read(8))[0]
                gu[l, e] = np.frombuffer(f.read(4 * D), np.float32); dn[l, e] = np.frombuffer(f.read(4 * MI), np.float32)
    return cnt, gu, dn


# Dense QDIMAT01 is independent of legacy routed QIMAT01. This reader is also
# the only ingress for the experimental dense requantizer's importance data.
DENSE_IMATRIX_HEAD = struct.Struct("<8sIIQ32sII")
DENSE_IMATRIX_RECORD = struct.Struct("<96sIIIIQ")
DENSE_IMATRIX_LIMIT = 32 * 1024 * 1024
DENSE_IMATRIX_NAME = re.compile(rb"layers\.(0|[1-9][0-9]{0,2})\.mlp\.(gate|up|down)_proj\.weight")


@dataclass(frozen=True)
class DenseImportance:
    shape: tuple
    samples: int
    sums: np.ndarray


@dataclass(frozen=True)
class DenseCalibration:
    method: int
    file_size: int
    sha256: str
    window: int
    windows: int
    records: dict
    shapes: dict


def _exact(f, n, part):
    b = f.read(n)
    if len(b) != n:
        raise ValueError("truncated " + part)
    return b


def _file_stamp(f):
    st = os.fstat(f.fileno())
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _dense_base_shapes(base, length):
    """Return name -> exact 2D shape only for ordinary native CPU dense MLPs."""
    base.seek(0)
    head = struct.Struct(C.HEADER_FMT)
    ent = struct.Struct(C.DIR_FMT)
    h = head.unpack(_exact(base, head.size, "native model header"))
    magic, ver, ndir, doff, toff, tlen = h[:6]
    dim, layers, experts, family = h[6], h[7], h[6 + 12], h[6 + 35]
    if (magic not in (b"VKLLM001", b"QWEN4PC1") or ver != C.VERSION
            or not 1 <= dim <= 65536 or not 1 <= layers <= 256 or family not in (0, 1, 2, 4)
            or not 1 <= ndir <= 65536 or not head.size <= toff <= doff <= length
            or not 0 < tlen <= doff - toff or ndir > (length - doff) // ent.size):
        raise ValueError("unsupported or malformed native dense imatrix base")
    prefixes = {("layers.%d.mlp." % layer).encode("ascii"): layer for layer in range(layers)}
    routes = {p + b"gate.weight": layer for p, layer in prefixes.items()}
    dispatch = {p + proj + b"_proj.weight" for p in prefixes for proj in (b"gate", b"up", b"down")}
    by_name = {}
    seen_routers = set()
    base.seek(doff)
    for _ in range(ndir):
        e = ent.unpack(_exact(base, ent.size, "native tensor directory"))
        name = e[0].split(b"\0", 1)[0]
        if name in routes:
            if name in seen_routers:
                raise ValueError("duplicate dense base router name")
            seen_routers.add(name)
        if name in dispatch:
            if name in by_name:
                raise ValueError("duplicate dense base tensor name")
            by_name[name] = e

    shapes = {}
    for prefix, layer in prefixes.items():
        if experts > 0 and prefix + b"gate.weight" in seen_routers:
            continue
        keys = [prefix + p + b"_proj.weight" for p in (b"gate", b"up", b"down")]
        if not all(k in by_name for k in keys):
            raise ValueError("base is missing an ordinary dense MLP tensor in layer %d" % layer)
        inter = by_name[keys[0]][3]
        if not 1 <= inter <= 65536:
            raise ValueError("dense base intermediate width is out of bounds")
        for key, shape in zip(keys, ((inter, dim), (inter, dim), (dim, inter))):
            _, qt, nd, rows, cols, _, _, off, nb = by_name[key]
            if (nd != 2 or (rows, cols) != shape or not head.size <= off <= toff
                    or not 0 < nb <= toff - off
                    or qt not in (C.T_F32, C.T_Q8, C.T_Q4, C.T_Q3, C.T_Q2A, C.T_IQ4NL, C.T_KF4, C.T_RP_Q8, C.T_RP_Q4, C.T_RP_KF4)):
                raise ValueError("invalid base tensor shape or extent: " + key.decode("ascii"))
            multiple = 256 if qt in (C.T_Q2A, C.T_Q3, C.T_RP_Q8, C.T_RP_Q4, C.T_RP_KF4) else 1 if qt == C.T_F32 else C.QB
            try:
                good = cols % multiple == 0 and (qt not in RP_BASE or rows % 4 == 0) and nb == rows * C.row_bytes(qt, cols)
            except KeyError:
                good = False
            if not good:
                raise ValueError("invalid base tensor packing: " + key.decode("ascii"))
            shapes[key.decode("ascii")] = shape
    return shapes


def load_dense_imatrix(path, base):
    """Read a validated artifact against an already open, seekable native base.

    Preserves the model file position. Never accept another precision or file
    by path/name/shape alone. A missing tensor record stays missing.
    """
    original_pos = base.tell()
    stamp = _file_stamp(base)
    try:
        with open(path, "rb") as f:
            file_size = os.fstat(f.fileno()).st_size
            if not DENSE_IMATRIX_HEAD.size <= file_size <= DENSE_IMATRIX_LIMIT:
                raise ValueError("dense imatrix extent is out of bounds")
            magic, method, nr, length, digest, window, windows = DENSE_IMATRIX_HEAD.unpack(
                _exact(f, DENSE_IMATRIX_HEAD.size, "dense imatrix header"))
            if (magic != b"QDIMAT01" or method != 1 or not 1 <= nr <= 3 * 256 or not 16 <= window <= 2048
                    or not 1 <= windows <= 512 or not 0 < length < (1 << 61)):
                raise ValueError("unsupported dense imatrix header")
            if stamp[2] != length:
                raise ValueError("dense imatrix base size does not match")
            shapes = _dense_base_shapes(base, length)
            if not nr <= len(shapes):
                raise ValueError("too many dense imatrix records for the base")
            records = {}
            expected_count = window * windows
            # Each term is a finite IEEE binary32 activation squared in FP64.
            max_sum = (float(np.finfo(np.float32).max) ** 2) * expected_count * (1 + 1e-9)
            for _ in range(nr):
                raw, rows, cols, axis, reserved, count = DENSE_IMATRIX_RECORD.unpack(
                    _exact(f, DENSE_IMATRIX_RECORD.size, "dense imatrix record"))
                raw_name, sep, padding = raw.partition(b"\0")
                if not sep or any(padding) or not DENSE_IMATRIX_NAME.fullmatch(raw_name):
                    raise ValueError("invalid dense imatrix tensor name")
                name = raw_name.decode("ascii")
                if (name in records or axis != 1 or reserved != 0 or count != expected_count
                        or not 1 <= cols <= 65536 or shapes.get(name) != (rows, cols)
                        or cols > (file_size - f.tell()) // 8):
                    raise ValueError("duplicate or incompatible dense imatrix record: " + name)
                sums = np.frombuffer(_exact(f, cols * 8, "dense imatrix input sums"), dtype="<f8")
                if not np.isfinite(sums).all() or (sums < 0).any() or (sums > max_sum).any():
                    raise ValueError("invalid dense imatrix sums: " + name)
                records[name] = DenseImportance((rows, cols), count, sums)
            if f.tell() != file_size or f.read(1):
                raise ValueError("unexpected bytes after dense imatrix records")
            for name, r in records.items():
                if name.endswith(".gate_proj.weight"):
                    up = records.get(name[:-len("gate_proj.weight")] + "up_proj.weight")
                    if up is not None and not np.array_equal(r.sums, up.sums):
                        raise ValueError("dense imatrix gate/up must share an input aggregate")
        base.seek(0)
        sha = hashlib.sha256()
        left = length
        while left:
            b = _exact(base, min(left, 4 * 1024 * 1024), "native dense imatrix base")
            sha.update(b)
            left -= len(b)
        if sha.digest() != digest or _file_stamp(base) != stamp or base.read(1):
            raise ValueError("dense imatrix base SHA-256 does not match the exact native file")
        return DenseCalibration(method, length, digest.hex(), window, windows, records, shapes)
    finally:
        base.seek(original_pos)


def dense_importance(calibration, name):
    """Return mean-one bounded channel weights, or None when no signal exists.

    Coverage, including valid zero records, is separate in calibration.records.
    Uncovered and all-zero tensors must keep a safe precision; never substitute
    a different tensor or decrease precision based on a zero energy vector.
    """
    rec = calibration.records.get(name)
    if rec is None:
        return None
    mean_square = rec.sums / rec.samples
    scale = float(mean_square.mean())
    if scale == 0.0:
        peak = float(rec.sums.max())
        if peak == 0.0:
            return None
        mean_square = rec.sums / peak  # retain a nonzero signal if averages underflow
        scale = float(mean_square.mean())
    return np.clip(mean_square / scale, 0.01, 50.0).astype(np.float32)


def inspect_dense_imatrix(imat_path, base_path):
    with open(base_path, "rb") as base:
        cal = load_dense_imatrix(imat_path, base)
    print("QDIMAT01 method=%d SHA-256=%s native_bytes=%d window=%d windows=%d coverage=%d/%d"
          % (cal.method, cal.sha256, cal.file_size, cal.window, cal.windows, len(cal.records), len(cal.shapes)))
    for name, (rows, cols) in cal.shapes.items():
        rec = cal.records.get(name)
        if rec is None:
            info = "uncovered; no precision reduction justified"
        else:
            rms = float(np.sqrt(rec.sums.mean() / rec.samples))
            info = "samples=%d rms=%.8g%s" % (rec.samples, rms, " (covered, all zero)" if rms == 0 else "")
        print("%s %dx%d input_axis=1 %s" % (name, rows, cols, info))



def importance(imat, name, e, cols):
    """Channel weights for expert e of the tensor 'name' (mean squared input, 1 = average); None without an imatrix."""
    if imat is None or not name.startswith("layers."):   # (the multi-token-prediction layer has no statistics)
        return None
    cnt, gu, dn = imat
    l = int(name.split(".")[1])
    sums = gu if "gate_up" in name else dn
    if sums.shape[-1] != cols:
        return None
    if cnt[l, e] >= 16:
        v = sums[l, e] / cnt[l, e]
    elif cnt[l].sum() > 0:                  # rarely used expert: the layer's average
        v = sums[l].sum(0) / cnt[l].sum()
    else:
        return None
    v = v / max(float(v.mean()), 1e-20)
    return np.clip(v, 0.01, 50.0).astype(np.float32)


def quant_experts(raw, qt, cols, E, nt, name, imat):
    """The experts of one layer (E x [rows, cols], in the engine's format qt) -> format nt, expert by expert (each has its own
    input importance), on all cores."""
    rb = C.row_bytes(qt, cols)
    per = len(raw) // E
    bits = 3 if nt == C.T_Q3 else 2

    def one(e):
        x = dequant(raw[e * per:(e + 1) * per], qt, cols)
        return C.quant_asym(x, bits, importance(imat, name, e, cols)).tobytes()
    return b"".join(C.POOL.map(one, range(E)))


def read_tensor(f, entry, lora=None):
    """A stored 2D tensor as float32 [rows, cols] (with the LoRA adapters' W + scale * B A merged in, if it has some)."""
    name, qt, shape, off, nb = entry
    f.seek(off)
    raw = f.read(nb)
    if qt == C.T_F32:
        x = np.frombuffer(raw, dtype=np.float32).reshape(-1, shape[-1]).copy()
    elif qt == C.T_F16:
        x = np.frombuffer(raw, dtype=np.float16).reshape(-1, shape[-1]).astype(np.float32)
    else:
        x = dequant(raw, qt, shape[-1])
    if lora and name in lora:
        x = x + C.lora_delta(lora[name])
    return x


# Projections that share an input are stored fused (their outputs side by side), in the
# order the engine expects. Each group: (name in the file, [tensors, in output order]).
COLUMN_GROUPS = [
    ("cols.attn_in", ["linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight",
                      "linear_attn.in_proj_b.weight", "linear_attn.in_proj_a.weight"]),
    ("cols.attn_in", ["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"]),
    ("cols.attn_out", ["linear_attn.out_proj.weight"]),
    ("cols.attn_out", ["self_attn.o_proj.weight"]),
    ("cols.gate_up", ["mlp.gate_proj.weight", "mlp.up_proj.weight"]),
    ("cols.down", ["mlp.down_proj.weight"]),
]


def add_columns(f, w, entries, qtype, lora=None):
    """For input skipping: each layer's projections again, transposed (one row per input)."""
    by_name = {e[0]: e for e in entries}
    layers = sorted({int(n.split(".")[1]) for n in by_name if n.startswith("layers.") and n.split(".")[1].isdigit()})
    if any(".mlp.experts" in n for n in by_name):
        print("  --columns: this is a mixture-of-experts model; input skipping supports dense models only")
        return
    done = 0
    for l in layers:
        pre = "layers.%d." % l
        if pre + "self_attn.indexer.index_qk_proj.weight" in by_name:
            continue
        for out_name, parts in COLUMN_GROUPS:
            names = [pre + p for p in parts]
            if not all(n in by_name for n in names):
                continue
            mats = [read_tensor(f, by_name[n], lora) for n in names]
            full = np.concatenate(mats, axis=0)              # [outputs, inputs]
            if full.shape[0] % C.QB:
                print("  %s%s: %d outputs is not a multiple of %d, left out" % (pre, out_name, full.shape[0], C.QB))
                continue
            qt = qtype if qtype is not None else by_name[names[0]][1]
            if qt not in (C.T_Q8, C.T_Q4, C.T_F32):
                qt = C.T_Q8
            cols = np.ascontiguousarray(full.T)              # [inputs, outputs]
            w.add(pre + out_name, qt, cols.shape, C.encode(cols, qt))
            done += 1
        print("  layer %d: column copies added" % l, flush=True)
    print("  --columns: %d column copies" % done)


def category(name):
    if ".ple.engram" in name:
        return "engram"
    if name.startswith("visual."):
        return "vision"
    if ".mlp.experts" in name:
        return "experts"
    return "dense"


EXPERT_GATE_KEYS = (".mlp.gate.weight", ".router.", "shared_expert_gate")
SENSITIVE_DENSE_KEYS = (
    "hyper_connection", "hc_norm", "input_mix_weight", "block_inject_weight",
    "conv1d", "a_log", "dt_bias", "in_proj_b", "in_proj_a", "norm", ".ple.key.", ".ple.value.", "indexer.",
    "mtp.e_proj", "mtp.h_proj", "mtp.fc",
)
HEAD_EMBED_NAMES = ("lm_head.weight", "embed_tokens.weight", "embed.weight", "tok_embeddings.weight")


def is_sensitive_dense(name, has_experts, shape=None):
    """True for control, routing, mixer, recurrent/conv/PLE, norm, MTP fusion or small 2D tensors."""
    low = name.lower()
    if has_experts and any(k in low for k in EXPERT_GATE_KEYS):
        return True
    if any(k in low for k in SENSITIVE_DENSE_KEYS):
        return True
    if shape is not None and len(shape) == 2 and shape[0] * shape[1] < 512 * 1024:
        return True
    return False


def is_head_or_embed(name):
    return name in HEAD_EMBED_NAMES


def dense_pilot_destination(path):
    """Fresh sibling publication; reject NT device/alternate data-stream names."""
    dst = os.path.abspath(path)
    parent, name = os.path.split(dst)
    if not name or not os.path.isdir(parent):
        raise ValueError("dense layout output needs an existing directory and a fresh filename")
    if os.name == "nt":
        stem = name.split(".")[0].rstrip(" ").upper()
        if (any(c in name for c in '\\/:*?"<>|') or name != name.rstrip(" .")
                or stem in {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
                or re.fullmatch(r"(?:COM|LPT)[0-9¹²³]", stem)):
            raise ValueError("unsafe Windows dense layout output pathname")
        # Accept ordinary drive paths/UNC; not Win32 device namespaces or ADS.
        drive, rel = os.path.splitdrive(dst)
        if ":" in rel or drive.startswith(("\\\\?\\", "\\\\.\\")):
            raise ValueError("unsafe Windows dense layout output pathname")
    dst = os.path.join(os.path.realpath(parent), name)
    if os.path.lexists(dst):
        raise FileExistsError("choose a fresh dense layout output file")
    return dst


def dense_pilot_slabs(src, entry):
    name, qt, shape, offset, _ = entry
    rows, cols = shape
    src.seek(offset)
    row_bytes = C.row_bytes(qt, cols)
    step = max(1, (1 << 20) // cols)  # at most ~4 MiB uncompressed per slab
    for r in range(0, rows, step):
        n = min(step, rows - r)
        raw = C.dense_pilot_read_exact(src, n * row_bytes)
        x = np.frombuffer(raw, dtype="<f4").reshape(n, cols) if qt == C.T_F32 else dequant(raw, qt, cols)
        if not np.isfinite(x).all() or np.max(np.abs(x)) > 65504:
            raise ValueError("non-finite/out-of-range matrix input: " + name)
        yield x


def dense_pilot_encode(x, target, weight, name):
    encoded = C.encode(x, target, imp=weight)
    rows, cols = x.shape
    if len(encoded) != rows * C.row_bytes(target, cols):
        raise ValueError("dense pilot encoder returned unexpected row extent: " + name)
    return encoded


def dense_pilot_score(src, entry, weight):
    """Score the candidate rows in their stored formats, including packed scales."""
    name, source_type, shape, _, _ = entry
    errors = {"q2a": 0.0, "q3": 0.0}
    for x in dense_pilot_slabs(src, entry):
        for label, target in (("q2a", C.T_Q2A), ("q3", C.T_Q3)):
            if target == source_type:
                continue  # these rows would be copied, with zero reconstruction error
            encoded = dense_pilot_encode(x, target, weight, name)
            delta = np.subtract(dequant(encoded, target, shape[1]), x, dtype=np.float64)
            np.square(delta, out=delta)
            delta *= weight
            errors[label] += float(delta.sum())
    if not all(np.isfinite(err) for err in errors.values()):
        raise ValueError("non-finite dense pilot reconstruction error: " + name)
    return errors


def dense_pilot_plan(src, entries, cal, mode, layers, allow_rounding):
    decisions = []
    for entry in entries:
        name, qt, shape, _, nb = entry
        role = C.dense_pilot_role(name, layers)
        rec = cal.records.get(name)
        coverage = "missing" if rec is None else "covered" if rec.sums.any() else "covered-zero"
        cols = shape[-1] if shape else 1
        reason = C.dense_pilot_reason(role, cols, qt, coverage)
        new_type = qt
        scores = None
        if reason == "calibrated":
            if mode == "importance" and role in ("gate", "up"):
                scores = dense_pilot_score(src, entry, dense_importance(cal, name))
            new_type = C.dense_pilot_type(mode, role, scores)
        rounded = new_type != qt and qt != C.T_F32
        if rounded and not allow_rounding:
            raise ValueError("would re-round a quantized source: " + name
                             + "; prefer original native F32 or pass --allow-requantized-source")
        rows = nb // C.row_bytes(qt, cols)
        decision = {
            "name": name, "shape": shape, "source_type": qt, "final_type": new_type,
            "coverage": coverage, "samples": rec.samples if rec is not None else 0,
            "reason": reason, "additional_rounding": rounded,
            "source_packed_bytes": nb, "packed_bytes": rows * C.row_bytes(new_type, cols),
            "source_scale_bytes": rows * C.dense_pilot_row_overhead(qt, cols),
            "scale_bytes": rows * C.dense_pilot_row_overhead(new_type, cols),
        }
        if scores is not None:
            decision["weighted_sse"] = scores
        decisions.append(decision)
    if not any(d["reason"] == "calibrated" for d in decisions):
        raise ValueError("no covered, nonzero, width-aligned middle dense MLP projections")
    return decisions


def dense_pilot_copy(dst, src, size):
    while size:
        b = C.dense_pilot_read_exact(src, min(size, 4 << 20))
        dst.write(b)
        size -= len(b)


def dense_pilot_write(src, dst, h, entries, cal, mode, decisions):
    """Write the prevalidated plan and its observational report to a private file."""
    def align_file():
        off = (dst.tell() + 63) // 64 * 64
        dst.seek(off)
        return off

    dst.seek(C.ENGRAM_ALIGN)
    directory = []
    for entry, d in zip(entries, decisions):
        name, qt, shape, src_off, nb = entry
        off = align_file()
        target = d["final_type"]
        if target == qt:
            src.seek(src_off)
            dense_pilot_copy(dst, src, nb)
        else:
            weight = dense_importance(cal, name)
            if weight is None:
                raise ValueError("calibration coverage changed for " + name)
            for x in dense_pilot_slabs(src, entry):
                dst.write(dense_pilot_encode(x, target, weight, name))
        wrote = dst.tell() - off
        if wrote != d["packed_bytes"]:
            raise ValueError("dense pilot tensor extent disagrees with its plan")
        directory.append((name, target, shape, off, wrote))

    payload_total = sum(d["packed_bytes"] for d in decisions)
    report = {
        "schema": "vkllm-dense-layout-1", "native_version": C.DENSE_PILOT_VERSION, "layout": mode,
        "calibration_method": cal.method, "calibration_window": cal.window, "calibration_windows": cal.windows,
        "source_sha256": cal.sha256, "source_file_bytes": cal.file_size,
        "source_payload_bytes": sum(d["source_packed_bytes"] for d in decisions),
        "output_payload_bytes": payload_total, "tokenizer_bytes": h[5], "decisions": decisions,
    }
    if mode == "importance":
        report["importance_policy"] = {"max_q2a_to_q3_sse_ratio": C.DENSE_PILOT_MAX_Q2A_ERROR_RATIO}
    report = json.dumps(report, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("ascii")
    if not 0 < len(report) <= C.DENSE_PILOT_MAX_REPORT:
        raise ValueError("dense pilot report exceeds bounds")
    off = align_file()
    dst.write(C.DENSE_PILOT_HEAD.pack(b"VDENSE01", 1, C.DENSE_PILOT_MODES[mode], len(report)))
    dst.write(report)
    dst.write(b"\0" * (-len(report) % 8))
    report_bytes = dst.tell() - off
    directory.append((C.DENSE_PILOT_META, C.T_I64, (report_bytes // 8,), off, report_bytes))

    tokoff = align_file()
    src.seek(h[4])
    dense_pilot_copy(dst, src, h[5])
    diroff = align_file()
    for name, qt, shape, doff, size in directory:
        dst.write(struct.pack(C.DIR_FMT, name.encode("ascii"), qt, len(shape),
                              *(shape + (0,) * (4 - len(shape))), doff, size))
    file_bytes = dst.tell()
    dst.seek(0)
    dst.write(struct.pack(C.HEADER_FMT, b"VKLLM001", C.DENSE_PILOT_VERSION,
                          len(directory), diroff, tokoff, h[5], *h[6:]))
    return file_bytes, payload_total, report_bytes


def run_dense_pilot(args):
    dst = dense_pilot_destination(args.dst)
    with open(args.src, "rb") as src:
        stamp = _file_stamp(src)
        h, entries, _ = C.dense_pilot_directory(src)
        if len(entries) == C.DENSE_PILOT_DIRECTORY_MAX:
            raise ValueError("native directory leaves no room for the pilot report")
        cal = load_dense_imatrix(args.dense_imatrix, src)
        if _file_stamp(src) != stamp:
            raise ValueError("native base changed while verifying the calibration")
        plan = dense_pilot_plan(src, entries, cal, args.dense_pilot, h[7], args.allow_requantized_source)
        if _file_stamp(src) != stamp:
            raise ValueError("native base changed while planning the dense layout")
        rounded = sum(d["additional_rounding"] for d in plan)
        if rounded:
            print("warning: dequantize/re-round %d tensors from a quantized base; lost precision is not recovered" % rounded,
                  file=sys.stderr, flush=True)
        fd, tmp = tempfile.mkstemp(prefix=".vkllm-dense-", suffix=".tmp", dir=os.path.dirname(dst))
        try:
            with os.fdopen(fd, "w+b") as out:
                actual, payload, metadata = dense_pilot_write(src, out, h, entries, cal, args.dense_pilot, plan)
                out.flush()
                os.fsync(out.fileno())
                if os.fstat(out.fileno()).st_size != actual or _file_stamp(src) != stamp:
                    raise ValueError("dense pilot output/source extent or source identity changed")
            # Both primitives refuse a destination that appeared after the
            # initial check, including hard links, symlinks and Windows aliases.
            if os.name == "nt":
                os.rename(tmp, dst)
                tmp = None
            else:
                os.link(tmp, dst)
        finally:
            if tmp is not None:
                try:
                    os.unlink(tmp)
                except OSError as err:
                    print("warning: cannot remove private dense pilot temporary file: %s" % err, file=sys.stderr)
    print("wrote CPU-only native v3 %s: %d file bytes, %d tensor bytes, %d embedded report bytes"
          % (args.dense_pilot, actual, payload, metadata))
    print("Inspect decisions and actual layout with tools/xray.py FILE --dense-layout.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="existing .vklm file")
    ap.add_argument("dst", nargs="?", help="new .vklm file (omit for inspection)")
    ap.add_argument("--dense", choices=("q4", "kf4", "q8", "q3"))
    ap.add_argument("--protect-sensitive", action="store_true",
                    help="keep sensitive routing, HyperConnection, conv/recurrent/PLE, norm, MTP fusion and small (<512K element) 2D dense tensors at their original precision")
    ap.add_argument("--keep-head", action="store_true",
                    help="keep lm_head and embedding tensors at their original precision")
    ap.add_argument("--experts", choices=EXPERT_CHOICES)
    ap.add_argument("--imatrix", help="expert input importance file (vkllm --imatrix-out)")
    ap.add_argument("--inspect-dense-imatrix", metavar="FILE", help="validate dense importance against src without writing a model")
    ap.add_argument("--dense-pilot", choices=tuple(C.DENSE_PILOT_MODES),
                    help="CPU-only v3 middle-MLP layout; q4/q3 controls, fixed mixed, or importance-scored Q2A/Q3")
    ap.add_argument("--dense-imatrix", metavar="FILE", help="native-file-bound dense calibration for --dense-pilot")
    ap.add_argument("--allow-requantized-source", action="store_true",
                    help="acknowledge additional rounding when changing a quantized --dense-pilot source")
    ap.add_argument("--engram", choices=("q4", "q8"))
    ap.add_argument("--columns", action="store_true", help="add column copies for input skipping")
    ap.add_argument("--lora", metavar="FILE", action="append", default=[], help="merge this LoRA adapter (.safetensors with lora_A / lora_B); repeatable")
    ap.add_argument("--lora-alpha", type=float, help="lora_alpha (default: adapter_config.json next to the adapter, else its metadata, else r)")
    ap.add_argument("--lora-allow-unmatched", action="store_true", help="only warn about adapter modules that match no tensor")
    args = ap.parse_args()
    try:
        require_operation(identify(args.src), "requant")
    except ValueError as e:
        ap.error(str(e))
    other_writes = (args.dense or args.experts or args.imatrix or args.engram or args.columns or args.lora
                    or args.lora_alpha is not None or args.lora_allow_unmatched
                    or args.protect_sensitive or args.keep_head)
    if args.dense_pilot:
        if not args.dst or not args.dense_imatrix or other_writes or args.inspect_dense_imatrix:
            ap.error("--dense-pilot requires src, fresh dst and --dense-imatrix, without other modes")
        try:
            run_dense_pilot(args)
        except (OSError, ValueError, MemoryError, struct.error) as e:
            ap.exit(1, "dense layout: %s\n" % e)
        return
    if args.dense_imatrix or args.allow_requantized_source:
        ap.error("--dense-imatrix and --allow-requantized-source require --dense-pilot")
    if args.inspect_dense_imatrix:
        if args.dst or other_writes:
            ap.error("--inspect-dense-imatrix is read-only and not a conversion option")
        try:
            inspect_dense_imatrix(args.inspect_dense_imatrix, args.src)
        except (OSError, ValueError) as e:
            ap.exit(1, "dense imatrix: %s\n" % e)
        return
    if not args.dst:
        ap.error("dst is required for conversion")
    if os.path.abspath(args.src) == os.path.abspath(args.dst):
        sys.exit("the new file must have a different name")
    target = {k: QNAMES[v] for k, v in (("dense", args.dense), ("experts", args.experts), ("engram", args.engram)) if v and v in QNAMES}
    iq2 = args.experts == "iq2_mix"
    imat = load_imatrix(args.imatrix) if args.imatrix else None
    if not target and not iq2 and not args.columns and not args.lora:
        sys.exit("nothing to change: give --dense, --experts, --engram, --columns and/or --lora")
    if args.lora_alpha is not None and not args.lora:
        sys.exit("--lora-alpha needs --lora")
    lora = {}
    for p in args.lora:
        C.load_lora(p, args.lora_alpha, lora)
    t0 = time.time()

    f = open(args.src, "rb")
    hsz = struct.calcsize(C.HEADER_FMT)
    h = struct.unpack(C.HEADER_FMT, f.read(hsz))
    magic, version, ndir, dir_off, tok_off, tok_len = h[:6]
    if magic not in (b"VKLLM001", b"QWEN4PC1"):   # files made before the rename have the old magic
        sys.exit("%s is not a .vklm model file" % args.src)
    if version != C.VERSION:
        sys.exit("this file was made by a different version of convert.py; convert the model again")
    cfg = list(h[6:6 + C.CFG_N]); eps, theta = h[6 + C.CFG_N:8 + C.CFG_N]; lt = list(h[8 + C.CFG_N])
    f.seek(tok_off); tok = f.read(tok_len)
    f.seek(dir_off)
    dsz = struct.calcsize(C.DIR_FMT)
    entries = []
    for _ in range(ndir):
        e = struct.unpack(C.DIR_FMT, f.read(dsz))
        name = e[0].split(b"\0")[0].decode()
        nd = e[2]
        entries.append((name, e[1], tuple(e[3:3 + nd]), e[7], e[8]))

    NL = cfg[1]
    if lora:   # every adapter module must name a stored 2D weight of the right size (checked before anything is written)
        by = {e[0]: e for e in entries}
        for n in sorted(lora):
            if n in by:
                if len(by[n][2]) != 2 or category(n) != "dense":
                    sys.exit("error: the adapter targets %s, which is not a plain dense weight (routed experts / engram are not supported)" % n)
                C.lora_check(n, lora[n], by[n][2])
        C.lora_unmatched(lora, [n for n in lora if n in by], args.lora_allow_unmatched)
        lora = {n: v for n, v in lora.items() if n in by}
        print("LoRA: %d adapter modules match tensors of %s; they are merged, all other tensors are copied" % (len(lora), os.path.basename(args.src)), flush=True)

    has_experts = cfg[12] > 0 or any(".mlp.experts" in e[0] for e in entries)

    def dense_protected(name, qt, shape=None):
        bt = RP_BASE.get(qt, qt)
        if category(name) != "dense" or bt not in (C.T_Q8, C.T_Q4, C.T_KF4, C.T_Q3):
            return False
        if args.keep_head and is_head_or_embed(name):
            return True
        if args.protect_sensitive:
            # Never double-quantize already-4-bit/3-bit weights onto another 4-bit grid
            if bt in (C.T_Q4, C.T_KF4, C.T_Q3) and target.get("dense") in (C.T_Q4, C.T_KF4, C.T_Q3):
                return True
            if is_sensitive_dense(name, has_experts, shape):
                return True
        return False

    def new_type(name, qt, cols=None, shape=None):
        cat = category(name)
        bt = RP_BASE.get(qt, qt)
        if iq2 and cat == "experts" and bt in (C.T_Q8, C.T_Q4, C.T_KF4):
            if not name.startswith("layers."):
                return qt                                   # the MTP layer keeps its precision
            l = int(name.split(".")[1])
            if l < 2 or l >= NL - 2:
                return qt                                   # first and last 2 layers keep their precision
            return C.T_Q2A if "gate_up" in name else C.T_Q3
        nt = target[cat] if cat in target and bt in (C.T_Q8, C.T_Q4, C.T_KF4, C.T_Q3) else qt
        if nt != qt and dense_protected(name, qt, shape):
            return qt
        if nt == C.T_Q3 and cat == "dense" and cols is not None and cols % 256:   # q3 needs whole groups of 8 blocks (256 weights)
            print("note: %s is %d wide (not a multiple of 256), stored as q4 instead of q3" % (name, cols), flush=True)
            nt = C.T_Q4
        return nt

    def new_size(name, qt, shape, nb):
        cols = shape[-1]
        nt = new_type(name, qt, cols, shape)
        if nt == qt:
            return nb
        return nb // C.row_bytes(qt, cols) * C.row_bytes(nt, cols)

    eng = [e for e in entries if category(e[0]) == "engram"]
    w = C.Writer(args.dst, new_size(*eng[0][:3], eng[0][4]) if eng else 0)
    total = sum(e[4] for e in entries)
    done = 0
    protected_count = 0
    dense_bytes_saved = 0
    for name, qt, shape, off, nb in entries:
        cols = shape[-1]
        cat = category(name)
        nt = new_type(name, qt, cols, shape)
        is_prot = (cat == "dense" and target.get("dense") not in (None, qt) and dense_protected(name, qt, shape))
        if is_prot:
            protected_count += 1
        is_eng = cat == "engram"
        if not is_eng:   # tensors are written one after another, 64-byte aligned
            w.end = (w.end + 63) // 64 * 64
            start = w.end
        else:
            start = w.engram_off
        f.seek(off)
        rb_in = C.row_bytes(qt, cols) if qt != C.T_I64 else cols * 8
        rows = nb // rb_in
        step = max(1, (64 << 20) // rb_in)   # ~64 MB at a time
        if qt in RP_BASE:
            step = max(4, (step // 4) * 4)
        pos = start
        merged = name in lora
        if merged:   # W + alpha/r * B A on the dequantized weight, encoded at the file's (or the requested) precision
            nt = RP_BASE.get(nt, nt)
            if nt not in (C.T_Q8, C.T_Q4, C.T_KF4, C.T_Q3, C.T_F32, C.T_F16):
                sys.exit("error: %s: cannot merge a LoRA into a tensor of this type" % name)
            out = C.encode(read_tensor(f, (name, qt, shape, off, nb), lora), nt)
            w.f.seek(pos); w.f.write(out); pos += len(out)
            step = rows + 1
        expert_asym = nt in (C.T_Q3, C.T_Q2A) and cat == "experts"
        if expert_asym:
            if cols % 256:
                sys.exit("%s: Q3/Q2 need experts with a width that is a multiple of 256" % name)
            raw = f.read(nb)
            out = quant_experts(raw, qt, cols, shape[0], nt, name, imat)
            w.f.seek(pos); w.f.write(out); pos += len(out)
            step = rows + 1   # nothing left for the loop below
        for r in range(0, rows, step if not expert_asym else rows + 1):
            if expert_asym or merged:
                break
            raw = f.read(min(step, rows - r) * rb_in)
            out = raw if nt == qt else C.encode(dequant(raw, qt, cols), nt)
            w.f.seek(pos); w.f.write(out); pos += len(out)
        size = pos - start
        if not is_eng:
            w.end = pos
        w.dir.append((name, nt, shape, start, size))
        done += nb
        if cat == "dense":
            dense_bytes_saved += nb - size
        if nt != qt:
            print("  %-60s %s -> %s%s" % (name[:60], TNAMES[qt], TNAMES[nt], " + LoRA" if merged else ""), flush=True)
        elif is_prot:
            print("  %-60s kept %s (protected)" % (name[:60], TNAMES[qt]), flush=True)
        elif nb > (256 << 20):
            print("  %-60s copied" % name[:60], flush=True)
    if args.columns:
        add_columns(f, w, entries, target.get("dense"), lora)
    f.close()
    w.finish(cfg, lt, eps, theta, tok)
    if lora:
        print("LoRA: %d tensors merged" % len(lora))
    if (args.protect_sensitive or args.dense) and cfg[12] > 0:
        expert_layer0_bytes = sum(
            dsize for dname, _, _, _, dsize in w.dir
            if dname.startswith("layers.0.mlp.experts.") and ("gate_up_proj" in dname or "down_proj" in dname)
        )
        if expert_layer0_bytes > 0:
            per_expert = expert_layer0_bytes / cfg[12]
            slots = int(dense_bytes_saved / per_expert)
            print("MoE dense summary: %d tensors protected, %.2f MB dense saved (~%d extra GPU expert slots at %.2f MB/expert)"
                  % (protected_count, dense_bytes_saved / 1e6, slots, per_expert / 1e6))
        else:
            print("MoE dense summary: %d tensors protected, %.2f MB dense saved"
                  % (protected_count, dense_bytes_saved / 1e6))
    print("done: %s (%.2f GB, was %.2f GB) in %.0f s" % (args.dst, os.path.getsize(args.dst) / 1e9,
                                                       os.path.getsize(args.src) / 1e9, time.time() - t0))


if __name__ == "__main__":
    main()
