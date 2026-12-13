"""Minimal GGUF reader + dequantizers (numpy only), used by convert.py to import llama.cpp GGUF files.

    g = GGUF(path)
    g.kv["inkling2_loop.block_count"]        metadata (arrays of numbers as lists; token arrays via g.array(key))
    g.tensors["blk.0.attn_q.weight"]         GTensor(name, dims (ggml order: dims[0] = row length), qtype, offset, nbytes)
    g.read(name, r0, r1)                     float32 rows r0:r1 of the tensor viewed as (rows, dims[0]) (rows = product of the other dims)

Types handled: F32 F16 BF16 Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 Q6_K IQ4_NL. Tested against the official gguf package (tests/test_gguf_read.py).
"""
import mmap, struct
import numpy as np

F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q6_K, IQ4_NL, BF16 = 0, 1, 2, 3, 6, 7, 8, 14, 20, 30
# type: (values per block, bytes per block)
BLOCK = {F32: (1, 4), F16: (1, 2), BF16: (1, 2), Q4_0: (32, 18), Q4_1: (32, 20), Q5_0: (32, 22), Q5_1: (32, 24), Q8_0: (32, 34),
         Q6_K: (256, 210), IQ4_NL: (32, 18)}
NAMES = {F32: "F32", F16: "F16", BF16: "BF16", Q4_0: "Q4_0", Q4_1: "Q4_1", Q5_0: "Q5_0", Q5_1: "Q5_1", Q8_0: "Q8_0", Q6_K: "Q6_K", IQ4_NL: "IQ4_NL"}
KVALUES_IQ4NL = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float32)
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


class GGUF:
    def __init__(self, path):
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        self.pos = 0
        if self.mm[:4] != b"GGUF":
            raise ValueError("not a GGUF file")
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
    elif qtype == Q6_K:
        ql, qh = b[..., 0:128], b[..., 128:192]
        sc = np.ascontiguousarray(b[..., 192:208]).view(np.int8).astype(np.float32)   # (..., 16)
        d = f16(b[..., 208:210])
        out = np.empty(b.shape[:-1] + (256,), np.float32)
        for h in range(2):
            l = ql[..., 64 * h:64 * h + 64]; hh = qh[..., 32 * h:32 * h + 32]; s = sc[..., 8 * h:8 * h + 8]
            q1 = ((l[..., :32] & 15) | (((hh >> 0) & 3) << 4)).astype(np.int8) - 32
            q2 = ((l[..., 32:] & 15) | (((hh >> 2) & 3) << 4)).astype(np.int8) - 32
            q3 = ((l[..., :32] >> 4) | (((hh >> 4) & 3) << 4)).astype(np.int8) - 32
            q4 = ((l[..., 32:] >> 4) | (((hh >> 6) & 3) << 4)).astype(np.int8) - 32
            sidx = np.arange(32) // 16
            for k, q in enumerate((q1, q2, q3, q4)):
                out[..., 128 * h + 32 * k:128 * h + 32 * k + 32] = d * s[..., 2 * k + sidx] * q.astype(np.float32)
        y = out
    else:
        raise ValueError("cannot dequantize type %d" % qtype)
    return np.ascontiguousarray(y.reshape(rows, cols), dtype=np.float32)
