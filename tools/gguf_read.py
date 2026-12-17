"""Minimal GGUF reader + dequantizers (numpy only), used by convert.py to import llama.cpp GGUF files.

    g = GGUF(path)
    g.kv[key]                                metadata (arrays of numbers as lists; token arrays via g.array(key))
    g.tensors["blk.0.attn_q.weight"]         GTensor(name, dims (ggml order: dims[0] = row length), qtype, offset, nbytes)
    g.read(name, r0, r1)                     float32 rows r0:r1 of the tensor viewed as (rows, dims[0])
    g.raw(name, r0, r1)                      the same rows raw (uint8, row_bytes wide)

    g = MultiGGUF(path)                      single or multi-shard view: auto-discovers model-00001-of-000NN.gguf
                                             siblings (both the llama.cpp split naming and single-shard HF files
                                             that use it); same API as GGUF, read() gathers the rows of a tensor
                                             across shards (the llama.cpp gguf-split row layering).

Decoders: F32 F16 BF16 Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 Q2_K Q3_K Q4_K Q5_K Q6_K IQ4_NL MXFP4.
K-quant layouts follow llama.cpp block_qX_K (256-element super-blocks); IQ4_NL is the 32-weight block with
the llama.cpp kvalues_iq4nl table; MXFP4 follows the ggml MX-format block used in recent GGUF files
(GGML_TYPE_MXFP4): 17 bytes per 32 weights = one UE8M0 shared scale exponent e (scale = 2^(e-127)) + 16 bytes
of E2M1 4-bit nibbles (value table [0, .5, 1, 1.5, 2, 3, 4, 6, -0, -.5, -1, -1.5, -2, -3, -4, -6],
low nibble first - the llama.cpp mxfp4 table).

Name mapping (gguf_to_hf_name / hf_to_gguf_name / gguf_to_vklm): llama/o1-style prefixes
("layers.N.", "model.layers.N.", "blk.N.", "o1_...blocks.N.", ...), lm_head/output/embed_tokens and the
attention / MLP suffix swaps. Unknown names are returned as-is or empty with layer markers kept - never
silently dropped: callers must report them.
"""
import mmap, os, re, struct
import numpy as np

F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 = 0, 1, 2, 3, 6, 7, 8
Q2_K, Q3_K, Q4_K, Q5_K, Q6_K = 10, 11, 12, 13, 14
IQ4_NL, BF16, MXFP4 = 20, 30, 39
# type: (values per block, bytes per block)
BLOCK = {F32: (1, 4), F16: (1, 2), BF16: (1, 2), Q4_0: (32, 18), Q4_1: (32, 20), Q5_0: (32, 22), Q5_1: (32, 24),
         Q8_0: (32, 34), Q2_K: (256, 84), Q3_K: (256, 110), Q4_K: (256, 144), Q5_K: (256, 176), Q6_K: (256, 210),
         IQ4_NL: (32, 18), MXFP4: (32, 17)}
NAMES = {F32: "F32", F16: "F16", BF16: "BF16", Q4_0: "Q4_0", Q4_1: "Q4_1", Q5_0: "Q5_0", Q5_1: "Q5_1",
         Q8_0: "Q8_0", Q2_K: "Q2_K", Q3_K: "Q3_K", Q4_K: "Q4_K", Q5_K: "Q5_K", Q6_K: "Q6_K", IQ4_NL: "IQ4_NL",
         MXFP4: "MXFP4"}
KVALUES_IQ4NL = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float32)
KVALUES_MXFP4 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
                         np.float32)
_SC = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


class GTensor:
    def __init__(self, name, dims, qtype, offset):
        self.name, self.dims, self.qtype, self.offset = name, tuple(dims), qtype, offset
        if qtype not in BLOCK:
            raise ValueError("%s: unsupported GGUF tensor type %d" % (name, qtype))
        bv, bb = BLOCK[qtype]
        self.cols = self.dims[0]
        self.rows = int(np.prod(self.dims[1:])) if len(self.dims) > 1 else 1
        if self.cols % bv:
            raise ValueError("%s: row length %d is not a multiple of the block size %d" % (name, self.cols, bv))
        self.row_bytes = self.cols // bv * bb
        self.nbytes = self.row_bytes * self.rows

    @property
    def shape(self):   # numpy order (outermost first)
        return tuple(reversed(self.dims))

    def size(self):
        return int(np.prod(self.dims)) if self.dims else 0


class GGUF:
    def __init__(self, path):
        self.path = path
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        self.pos = 0
        if self.mm[:4] != b"GGUF":
            raise ValueError("not a GGUF file: %s" % path)
        self.pos = 4
        self.version = self._u("I")
        nt, nkv = self._u("Q"), self._u("Q")
        self.kv, self.arrays = {}, {}
        for _ in range(nkv):
            k = self._str()
            t = self._u("I")
            if t == 9:
                et, n = self._u("I"), self._u("Q")
                self.arrays[k] = (et, n, self.pos)
                self._skip_array(et, n)
            else:
                self.kv[k] = self._val(t)
        infos = []
        for _ in range(nt):
            name = self._str()
            nd = self._u("I")
            dims = [self._u("Q") for _ in range(nd)]
            qt, off = self._u("I"), self._u("Q")
            infos.append((name, dims, qt, off))
        align = int(self.kv.get("general.alignment", 32))
        self.data0 = (self.pos + align - 1) // align * align
        self.tensors = {n: GTensor(n, d, q, o) for n, d, q, o in infos}

    def _u(self, c):
        v = struct.unpack_from("<" + c, self.mm, self.pos)[0]
        self.pos += struct.calcsize(c)
        return v

    def _str(self):
        n = self._u("Q")
        s = bytes(self.mm[self.pos:self.pos + n]).decode("utf-8", "replace")
        self.pos += n
        return s

    def _val(self, t):
        if t in _SC:
            return self._u(_SC[t])
        if t == 8:
            return self._str()
        raise ValueError("bad GGUF value type %d" % t)

    def _skip_array(self, et, n):
        if et in _SC:
            self.pos += struct.calcsize(_SC[et]) * n
        elif et == 8:
            for _ in range(n):
                ln = self._u("Q")
                self.pos += ln
        else:
            raise ValueError("bad GGUF array type %d" % et)

    def array(self, key):
        """A metadata array: list of str (token lists, as bytes -> str) or numbers."""
        et, n, pos = self.arrays[key]
        if et in _SC:
            return list(np.frombuffer(self.mm, dtype=np.dtype("<" + _SC[et]), count=n, offset=pos))
        out, p = [], pos
        for _ in range(n):
            ln = struct.unpack_from("<Q", self.mm, p)[0]
            out.append(bytes(self.mm[p + 8:p + 8 + ln]).decode("utf-8", "replace"))
            p += 8 + ln
        return out

    def raw(self, name, r0=0, r1=None):
        t = self.tensors[name]
        r1 = t.rows if r1 is None else r1
        a = self.data0 + t.offset + r0 * t.row_bytes
        return np.frombuffer(self.mm, dtype=np.uint8, count=(r1 - r0) * t.row_bytes, offset=a).reshape(r1 - r0, t.row_bytes)

    def read(self, name, r0=0, r1=None):
        t = self.tensors[name]
        r1 = t.rows if r1 is None else r1
        return dequant(self.raw(name, r0, r1), t.qtype, t.cols)


# ----------------------------------------------------------------------------- multi-shard
_SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def discover_shards(path, k=None):
    """Sibling shards of a llama.cpp split GGUF (model-00001-of-000NN.gguf naming).

    Ordered shard paths, or ([path], None) for a plain single file. Tolerates a one-part
    split of a whole HF model (*-00001-of-00001.gguf with safetensors-style names)."""
    p = os.path.abspath(path)
    m = _SHARD_RE.match(os.path.basename(p))
    if not m:
        return [p], None
    prefix, total = m.group(1), int(m.group(3))
    if k is not None and k != total:
        raise ValueError("shard count mismatch: %s declares %d files, expected %d" % (path, total, k))
    parts = [os.path.join(os.path.dirname(p), "%s-%05d-of-%05d.gguf" % (prefix, i, total)) for i in range(1, total + 1)]
    missing = [x for x in parts if not os.path.exists(x)]
    if missing:
        raise FileNotFoundError("missing shard(s): %s" % ", ".join(missing))
    return parts, total


def split_rows(rows, k, i):
    """contiguous row range (lo, hi) of shard i of k: llama.cpp gguf-split stores a tensor in
    row-major order and hands shard i rows [i*rows//k, (i+1)*rows//k) dims[1:] plane-wise."""
    return rows * i // k, rows * (i + 1) // k


class MultiGGUF:
    """Logical view over a (possibly split) GGUF file; the single-file GGUF class is used unchanged.

    The views are (rows, row_bytes), so r0/r1 never split inside a row."""

    def __init__(self, paths):
        if isinstance(paths, str):
            paths, self.k = discover_shards(paths)
        else:
            paths = [os.path.abspath(p) for p in paths]
            self.k = len(paths)
        self.paths = paths
        self.shards = [GGUF(p) for p in paths]
        self.kv = self.shards[0].kv
        self.arrays = self.shards[0].arrays
        self.name = os.path.basename(paths[0])
        present = {}   # name -> [GGUF shard or None] per shard index
        for idx, s in enumerate(self.shards):
            for n in s.tensors:
                if n not in present:
                    present[n] = [None] * len(self.shards)
                present[n][idx] = s
        reps, pieces = {}, {}
        for n, owners in present.items():
            t0 = next(o.tensors[n] for o in owners if o is not None)
            if sum(o is not None for o in owners) == 1:
                s = next(o for o in owners if o is not None)
                pieces[n] = [(s, 0, t0.rows)]   # whole tensor lives in one shard (thin or layer-split)
            else:
                seg = []
                for i, s in enumerate(owners):
                    if s is None:
                        continue
                    lo, hi = split_rows(s.tensors[n].rows, len(self.shards), i)
                    if hi > lo:
                        seg.append((s, lo, hi))
                lo0 = min(lo for _, lo, _ in seg)
                hi0 = max(hi for _, _, hi in seg)
                if lo0 != 0 or sum(hi - lo for _, lo, hi in seg) != hi0:
                    raise ValueError("%s: unsupported row split (segments %r)" % (n, [(lo, hi) for _, lo, hi in seg]))
                pieces[n] = seg
            reps[n] = GTensor(n, t0.dims, t0.qtype, t0.offset)
        self.tensors = {n: reps[n] for n in present}
        self.pieces = pieces

    def array(self, key):
        return self.shards[0].array(key)

    def raw(self, name, r0=0, r1=None):
        t = self.tensors[name]
        r1 = t.rows if r1 is None else r1
        r0 = min(max(r0, 0), r1)
        out = [s.raw(name, max(lo, r0), min(hi, r1)) for s, lo, hi in self.pieces[name] if min(hi, r1) > max(lo, r0)]
        if sum(x.shape[0] for x in out) != r1 - r0:
            raise ValueError("%s: unsupported row split" % name)
        return out[0] if len(out) == 1 else np.concatenate(out, axis=0)

    def read(self, name, r0=0, r1=None):
        t = self.tensors[name]
        r1 = t.rows if r1 is None else r1
        r0 = min(max(r0, 0), r1)
        out = [s.read(name, max(lo, r0), min(hi, r1)) for s, lo, hi in self.pieces[name] if min(hi, r1) > max(lo, r0)]
        if sum(x.shape[0] for x in out) != r1 - r0:
            raise ValueError("%s: unsupported row split" % name)
        return out[0] if len(out) == 1 else np.concatenate(out, axis=0)


# ----------------------------------------------------------------------------- dequantization


def dequant(raw, qtype, cols):
    """raw: (rows, row_bytes) uint8 -> float32 (rows, cols)"""
    rows = raw.shape[0]
    if qtype == F32:
        return np.frombuffer(raw.tobytes(), np.float32).reshape(rows, cols).copy()
    if qtype == F16:
        return np.frombuffer(raw.tobytes(), np.float16).reshape(rows, cols).astype(np.float32)
    if qtype == BF16:
        u = np.frombuffer(raw.tobytes(), np.uint16).reshape(rows, cols).astype(np.uint32) << 16
        return u.view(np.float32)
    bv, bb = BLOCK[qtype]
    b = np.ascontiguousarray(raw).reshape(rows, cols // bv, bb)
    f16 = lambda x: np.ascontiguousarray(x).view(np.float16).astype(np.float32)   # (...,2) bytes -> (...,1)
    if qtype == IQ4_NL:
        d = f16(b[..., 0:2])
        qs = b[..., 2:18]
        y = np.concatenate([KVALUES_IQ4NL[qs & 15], KVALUES_IQ4NL[qs >> 4]], axis=-1) * d
    elif qtype == Q4_0:
        d = f16(b[..., 0:2]); qs = b[..., 2:18]
        y = np.concatenate([(qs & 15).astype(np.float32) - 8, (qs >> 4).astype(np.float32) - 8], axis=-1) * d
    elif qtype == Q4_1:
        d = f16(b[..., 0:2]); m = f16(b[..., 2:4]); qs = b[..., 4:20]
        y = np.concatenate([(qs & 15), (qs >> 4)], axis=-1).astype(np.float32) * d + m
    elif qtype in (Q5_0, Q5_1):
        d = f16(b[..., 0:2])
        o = 2
        if qtype == Q5_1:
            m = f16(b[..., 2:4]); o = 4
        qh = np.ascontiguousarray(b[..., o:o + 4]).view(np.uint32)   # (...,1)
        qs = b[..., o + 4:o + 20]
        j = np.arange(16, dtype=np.uint32)
        h0 = (((qh >> j) << 4) & 0x10).astype(np.uint8)
        h1 = ((qh >> (j + 12)) & 0x10).astype(np.uint8)
        q = np.concatenate([(qs & 15) | h0, (qs >> 4) | h1], axis=-1).astype(np.float32)
        y = q * d + m if qtype == Q5_1 else (q - 16) * d
    elif qtype == Q8_0:
        d = f16(b[..., 0:2]); y = b[..., 2:34].view(np.int8).astype(np.float32) * d
    elif qtype == MXFP4:    # UE8M0 shared scale, E2M1 nibbles low-first (llama.cpp mxfp4 table)
        sc = np.exp2(b[..., 0:1].astype(np.float32) - np.float32(127.0))
        qs = b[..., 1:17]
        y = np.concatenate([KVALUES_MXFP4[qs & 15], KVALUES_MXFP4[qs >> 4]], axis=-1) * sc
    elif qtype == Q2_K:     # scales(u8,16) + qs(u8,64) + d + dmin (llama.cpp block_q2_K)
        scales = b[..., 0:16]
        qs = b[..., 16:80]
        d = f16(b[..., 80:82]); dmin = f16(b[..., 82:84])
        dl = d * (scales & 15).astype(np.float32)
        ml = dmin * (scales >> 4).astype(np.float32)
        out = np.empty(b.shape[:-1] + (256,), np.float32)
        is_idx = 0
        for h in range(2):
            q = qs[..., 32 * h:32 * h + 32]
            for shift in (0, 2, 4, 6):
                for qq, off in ((q[..., 0:16], 0), (q[..., 16:32], 16)):
                    y0 = 128 * h + (shift >> 1) * 32 + off
                    out[..., y0:y0 + 16] = dl[..., is_idx:is_idx + 1] * ((qq >> shift) & 3).astype(np.float32) - ml[..., is_idx:is_idx + 1]
                is_idx += 1
        y = out
    elif qtype == Q3_K:     # hmask(u8,32) + qs(u8,64) + scales(u8,12) + d (llama.cpp block_q3_K)
        hmask = b[..., 0:32]
        qs = b[..., 32:96]
        sbytes = np.ascontiguousarray(b[..., 96:108]).view(np.uint32)   # (...,3)
        d = f16(b[..., 108:110])
        km1 = np.uint32(0x03030303)
        km2 = np.uint32(0x0F0F0F0F)
        a0 = sbytes[..., 0]; a1 = sbytes[..., 1]; tmp = sbytes[..., 2]
        aux = np.empty(b.shape[:-1] + (4,), np.uint32)
        aux[..., 0] = (a0 & km2) | (((tmp >> 0) & km1) << 4)
        aux[..., 1] = (a1 & km2) | (((tmp >> 2) & km1) << 4)
        aux[..., 2] = ((a0 >> 4) & km2) | (((tmp >> 4) & km1) << 4)
        aux[..., 3] = ((a1 >> 4) & km2) | (((tmp >> 6) & km1) << 4)
        scales = aux.view(np.uint8).astype(np.int16) - 32
        dl = d * scales.astype(np.float32)
        out = np.empty(b.shape[:-1] + (256,), np.float32)
        is_idx = 0
        m_bit = 1
        for h in range(2):
            q = qs[..., 32 * h:32 * h + 32]
            for shift in (0, 2, 4, 6):
                for qq, hh, off in ((q[..., 0:16], hmask[..., 0:16], 0), (q[..., 16:32], hmask[..., 16:32], 16)):
                    qv = ((qq >> shift) & 3).astype(np.int16) - np.where((hh & m_bit) != 0, 0, 4)
                    y0 = 128 * h + (shift >> 1) * 32 + off
                    out[..., y0:y0 + 16] = dl[..., is_idx:is_idx + 1] * qv.astype(np.float32)
                is_idx += 1
                m_bit <<= 1
        y = out
    elif qtype in (Q4_K, Q5_K):   # d + dmin + scales(u8,12) [+ qh(u8,32)] + qs(u8,128)
        d = f16(b[..., 0:2]); dmin = f16(b[..., 2:4])
        sb = b[..., 4:16].astype(np.uint16)
        sc = np.empty(b.shape[:-1] + (8,), np.float32)
        mn = np.empty(b.shape[:-1] + (8,), np.float32)
        sc[..., 0:4] = (sb[..., 0:4] & 63).astype(np.float32)
        mn[..., 0:4] = (sb[..., 4:8] & 63).astype(np.float32)
        sc[..., 4:8] = ((sb[..., 8:12] & 15) | ((sb[..., 0:4] >> 6) << 4)).astype(np.float32)
        mn[..., 4:8] = ((sb[..., 8:12] >> 4) | ((sb[..., 4:8] >> 6) << 4)).astype(np.float32)
        o = 16
        if qtype == Q5_K:
            qh = b[..., 16:48]; o = 48
        qs = b[..., o:o + 128]
        out = np.empty(b.shape[:-1] + (256,), np.float32)
        for g in range(4):
            q = qs[..., 32 * g:32 * g + 32]
            q1 = (q & 15).astype(np.float32)
            q2 = (q >> 4).astype(np.float32)
            if qtype == Q5_K:
                q1 = q1 + np.where((qh & (1 << (2 * g))) != 0, 16.0, 0.0)
                q2 = q2 + np.where((qh & (1 << (2 * g + 1))) != 0, 16.0, 0.0)
            out[..., 64 * g:64 * g + 32] = d * sc[..., 2 * g:2 * g + 1] * q1 - dmin * mn[..., 2 * g:2 * g + 1]
            out[..., 64 * g + 32:64 * g + 64] = d * sc[..., 2 * g + 1:2 * g + 2] * q2 - dmin * mn[..., 2 * g + 1:2 * g + 2]
        y = out
    elif qtype == Q6_K:
        y = _dequant_q6k(b, f16)
    else:
        raise ValueError("cannot dequantize type %d" % qtype)
    return np.ascontiguousarray(y.reshape(rows, cols), dtype=np.float32)


def _dequant_q6k(b, f16):
    ql, qh = b[..., 0:128], b[..., 128:192]
    sc = np.ascontiguousarray(b[..., 192:208]).view(np.int8).astype(np.float32)   # (..., 16)
    d = f16(b[..., 208:210])
    out = np.empty(b.shape[:-1] + (256,), np.float32)
    for h in range(2):
        l = ql[..., 64 * h:64 * h + 64]; hh = qh[..., 32 * h:32 * h + 32]
        s = sc[..., 8 * h:8 * h + 8]
        q1 = ((l[..., :32] & 15) | (((hh >> 0) & 3) << 4)).astype(np.int8) - 32
        q2 = ((l[..., 32:] & 15) | (((hh >> 2) & 3) << 4)).astype(np.int8) - 32
        q3 = ((l[..., :32] >> 4) | (((hh >> 4) & 3) << 4)).astype(np.int8) - 32
        q4 = ((l[..., 32:] >> 4) | (((hh >> 6) & 3) << 4)).astype(np.int8) - 32
        sidx = np.arange(32) // 16
        for k, q in enumerate((q1, q2, q3, q4)):
            out[..., 128 * h + 32 * k:128 * h + 32 * k + 32] = d * s[..., 2 * k + sidx] * q.astype(np.float32)
    return out


# ----------------------------------------------------------------------------- tensor name mapping
HF_GLOBAL = {"lm_head.weight": "output.weight", "model.embed_tokens.weight": "token_embd.weight"}

HF_LAYER = {
    "self_attn.q_proj": "attn_q", "self_attn.q": "attn_q", "self_attn.k_proj": "attn_k",
    "self_attn.k": "attn_k", "self_attn.v_proj": "attn_v", "self_attn.v": "attn_v",
    "self_attn.o_proj": "attn_output", "self_attn.out_proj": "attn_output",
    "self_attn.q_norm": "attn_q_norm", "self_attn.k_norm": "attn_k_norm",
    "input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm",
    "post_attention_layer_norm": "ffn_norm",
    "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down",
    "mlp.gate": "ffn_gate_inp", "mlp.experts.gate_up_proj": "ffn_gate_up_exps",
    "mlp.experts.down_proj": "ffn_down_exps", "mlp.experts.gate_proj": "ffn_gate_exps",
    "mlp.experts.up_proj": "ffn_up_exps", "mlp.router.classifier": "ffn_router", "mlp.router": "ffn_router",
    "mlp.shared_expert.gate_proj": "ffn_gate_shexp", "mlp.shared_expert.up_proj": "ffn_up_shexp",
    "mlp.shared_expert.down_proj": "ffn_down_shexp",
}

_LAYER_TAG = re.compile(
    r"^(?:o1_)?(?:mo[eE]_)?(?:safetensors_)?(?:model_)?(?:model\.)?"
    r"(layers|blocks|h|module_list|language_model\.layers|language_model\.model\.layers)\.?(\d+)\.(.+)$")

_BLK_TAG = re.compile(r"^(?:blk|block)\.(\d+)\.(.+)$")


def _layer_bits(name):
    """(layer_index, tail, is_layer) with llama/o1-style prefixes (layers.N. / model.layers.N. / blk.N.) stripped."""
    m = _LAYER_TAG.match(name) or _BLK_TAG.match(name)
    if m:
        return int(m.group(1)), m.group(2), True
    return -1, name, False


def hf_to_gguf_name(name):
    """Hugging Face safetensors name -> llama.cpp GGUF name ("" when unmapped: the caller must report it)."""
    if name.endswith(".lm_head.weight") or name in ("lm_head.weight", "output.weight"):
        return "output.weight"
    key = name
    for pre in ("model.", "model.model.", "language_model.", "model.language_model."):
        if key.startswith(pre):
            key = key[len(pre):]
            break
    if key == "embed_tokens.weight":
        return "token_embd.weight"
    i, tail, ok = _layer_bits(name)
    if ok:
        tail = tail.replace(".weight", "").replace(".bias", "")
        head = HF_LAYER.get(tail)
        if head:
            return "blk.%d.%s" % (i, head)
        norm = {"output_layernorm": "output_norm", "norm": "output_norm",
                "input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm",
                "post_attention_layer_norm": "ffn_norm"}.get(tail)
        if norm:
            return "blk.%d.%s" % (i, norm)
    return ""


def gguf_to_hf_name(name):
    """GGUF name -> Hugging Face safetensors name (as-is when unmapped, so the caller reports it)."""
    if name == "token_embd.weight":
        return "model.embed_tokens.weight"
    if name in ("output.weight", "lm_head.weight"):
        return "lm_head.weight"
    if name == "output_norm.weight":
        return "model.norm.weight"
    i, tail, ok = _layer_bits(name)
    if ok:
        tail = tail.replace(".weight", "").replace(".bias", "")
        hf = {v: k for k, v in HF_LAYER.items()}.get(tail)
        if hf:
            return "model.layers.%d.%s" % (i, hf)
    return name


def gguf_to_vklm(name):
    """GGUF name -> the .vklm naming of tools/convert.py ("layers.N.attn.qkv.weight", "embed_tokens.weight", ...).

    The known suffix maps live here (single source for xray.py and convert.py); unknown tensors come
    back as "" so the caller can abort instead of silently dropping weights."""
    if name == "token_embd.weight":
        return "embed_tokens.weight"
    if name in ("output.weight", "lm_head.weight"):
        return "lm_head.weight"
    if name == "output_norm.weight":
        return "norm.weight"
    if name == "token_embd_norm.weight":
        return "embed_norm.weight"
    i, tail, ok = _layer_bits(name)
    if not ok:
        return ""
    tail = tail.replace(".weight", "").replace(".bias", "")
    direct = {"output_res_query": "output_res_query", "ffn_gate_up_exps": "mlp.experts.gate_up_proj",
              "ffn_down_exps": "mlp.experts.down_proj", "ffn_gate_inp": "mlp.gate.weight",
              "exp_probs_b": "mlp.gate.e_score_correction_bias"}
    if tail in direct:
        return "layers.%d." % i + direct[tail]
    m = {"attn_q": "attn.q", "attn_k": "attn.k", "attn_v": "attn.v", "attn_output": "attn.output",
         "attn_norm": "attn.norm", "attn_q_norm": "attn.q_norm", "attn_k_norm": "attn.k_norm",
         "ffn_norm": "ffn.norm", "ffn_gate": "mlp.gate", "ffn_up": "mlp.up", "ffn_down": "mlp.down"}.get(tail)
    if m:
        return "layers.%d.%s.weight" % (i, m)
    return ""




def vklm_to_gguf(name):
    """The .vklm tensor naming of tools/convert.py -> llama.cpp GGUF name ("" when unknown).

    Handles both namings convert.py writes: the Qwen style (layers.N.attn.q / mlp.gate) and the
    Inkling-2 GGUF passthrough style (layers.N.attn_q / mlp.experts.gate_up_proj). Unknown tensors
    return "" so callers can report instead of dropping."""
    _VK_SUF = {"attn.q": "attn_q", "attn.k": "attn_k", "attn.v": "attn_v", "attn.output": "attn_output",
               "attn.norm": "attn_norm", "attn.q_norm": "attn_q_norm", "attn.k_norm": "attn_k_norm",
               "ffn.norm": "ffn_norm", "mlp.gate": "ffn_gate", "mlp.up": "ffn_up", "mlp.down": "ffn_down",
               "mlp.gate_inp": "ffn_gate_inp", "mlp.experts.gate_up_proj": "ffn_gate_up_exps",
               "mlp.experts.down_proj": "ffn_down_exps", "mlp.gate.e_score_correction_bias": "exp_probs_b",
               "attn.qkv": "attn_qkv", "mlp.experts.gate": "ffn_gate_exps", "mlp.experts.up": "ffn_up_exps",
               "mlp.experts.down": "ffn_down_exps", "mlp.shared_expert.gate": "ffn_gate_shexp",
               "mlp.shared_expert.up": "ffn_up_shexp", "mlp.shared_expert.down": "ffn_down_shexp"}
    if name == "embed_tokens.weight":
        return "token_embd.weight"
    if name in ("lm_head.weight", "output.weight"):
        return "output.weight"
    if name == "norm.weight":
        return "output_norm.weight"
    if name == "embed_norm.weight":
        return "token_embd_norm.weight"
    i, tail, ok = _layer_bits(name)
    if not ok:
        return ""
    tail = tail.replace(".weight", "").replace(".bias", "")
    if tail in _VK_SUF:
        return "blk.%d.%s" % (i, _VK_SUF[tail])
    if tail.startswith(("attn_", "ffn_")):
        return "blk.%d.%s" % (i, tail)   # Inkling passthrough suffixes already gguf-shaped
    return ""