"""Zero-GPU x-ray for .vklm and .gguf model files: inspect tensor shapes / quant types / memory
footprint, and diff quantization drift between two files without loading a GPU.

Modes:
  python tools/xray.py MODEL.vklm            inspect: header, tensor directory, memory footprint
  python tools/xray.py MODEL.gguf            inspect: GGUF metadata (shards auto-discovered), tensor table
  python tools/xray.py A.vklm B.gguf         diff: decode shared tensors (name-mapped) and report
                                             max abs / relative drift and RMSE per tensor
  python tools/xray.py A.vklm B.vklm --names layers.0.attn.q  same, limited to matching names/prefixes

The diff mode compares the same named tensors across the two files even when their quant types
differ (e.g. KF4 / Q3 / Q4 vs an F16 / BF16 / Q8 reference): every side is decoded to float32 with
the pure-NumPy decoders in gguf_read.py (GGUF) and the block layouts of convert.py (vklm).
No torch, no CUDA, no inference - header + weights only.
"""
import argparse, json, math, os, struct, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_read as GR
from package_identity import header_identity, identify, require_operation

# ----------------------------------------------------------------------------- .vklm layout
# (src/model.h: VkllmHeader / VkllmTensor; same structs tools/ceiling.py reads)
VK_MAGICS = (b"VKLLM001", b"QWEN4PC1")
HEADER_FMT = "<8sII3Q64i2f256s"
DIR_FMT = "<96sII4QQQ"

# tensor types written by tools/convert.py -> (name, bytes per parameter)
VK_TYPES = {0: ("f32", 4.0), 1: ("q8", 1.0), 2: ("q4", 0.5), 3: ("i64", 8.0), 4: ("f16", 2.0),
            6: ("q3", 0.375), 7: ("q2", 0.25), 8: ("iq4nl", 0.5), 9: ("kf4", 0.5),
            40: ("rp_q8", 1.0), 41: ("rp_q4", 0.5), 42: ("rp_kf4", 0.5)}
QB = 32
KF4_VALUES = np.array((-127, -96, -75, -58, -43, -30, -18, -6, 6, 18, 30, 43, 58, 75, 96, 127), np.float32)


def vk_row_bytes(qtype, cols):
    nb = cols // QB
    sizes = {0: cols * 4, 1: nb * 2 + cols, 2: nb * 2 + cols // 2, 3: cols * 8, 4: cols * 2,
             6: 4 + nb * 2 + nb // 8 * 96, 7: 4 + nb * 2 + nb // 8 * 64, 8: nb * 2 + cols // 2,
             9: nb * 2 + cols // 2,
             40: nb * 2 + cols, 41: nb * 2 + cols // 2, 42: nb * 2 + cols // 2}
    return sizes[qtype]


def _directory(f, count, offset, minimum):
    size = os.fstat(f.fileno()).st_size
    entry = struct.Struct(DIR_FMT)
    if not 0 < count <= 100000 or not minimum <= offset <= size - count * entry.size:
        raise ValueError("invalid tensor directory extent")
    f.seek(offset)
    tensors = []
    for _ in range(count):
        raw = f.read(entry.size)
        if len(raw) != entry.size:
            raise ValueError("short tensor directory")
        name, qt, ndim, *dims, off, nbytes = entry.unpack(raw)
        if ndim > 4 or off > size or nbytes > size - off:
            raise ValueError("invalid tensor dimension or extent")
        name = name.split(b"\0", 1)[0].decode("utf-8", "replace")
        tensors.append(dict(name=name, type=qt, shape=dims[:ndim], nbytes=nbytes, off=off))
    return tensors


def vk_meta(path):
    """Classic header + directory. Recheck the opened handle before any seek."""
    with open(path, "rb", buffering=0) as f:
        prefix = f.read(16)
        ident = header_identity(prefix)
        if ident.route != "classic-reader":
            raise ValueError(f"{path}: expected classic text, got {ident.reason or ident.route}")
        hdr = prefix + f.read(struct.calcsize(HEADER_FMT) - len(prefix))
        if len(hdr) != struct.calcsize(HEADER_FMT):
            raise ValueError(f"{path}: short classic header")
        _, _, count, directory, _, _, *cfg, eps, theta, lt = struct.unpack(HEADER_FMT, hdr)
        return cfg, lt, _directory(f, count, directory, len(hdr))


def inspect_loopres(path):
    """Read the required graph and check router directory bindings without loading weights."""
    import loopres
    with open(path, "rb", buffering=0) as f:
        fmt = struct.Struct("<8sI4sI3Q64i2f256s")
        prefix = f.read(16)
        if header_identity(prefix).tag != "LR01":
            raise ValueError("expected native v6 LR01")
        h = fmt.unpack(prefix + f.read(fmt.size - len(prefix)))
        count, directory, tok, length, width, layers = h[3:9]
        if width != 5120 or not 4096 <= tok < directory or not 12 <= length <= directory - tok:
            raise ValueError("invalid LR01 width or tokenizer extent")
        graph = loopres.read_graph(f, layers)
        tensors = _directory(f, count, directory, 4096)
    expected = loopres.router_shapes()
    names, end, router_bytes = set(), 4096, 0
    for t in sorted(tensors, key=lambda x: x["off"]):
        name = t["name"]
        if (not name or name in names or t["off"] % 64 or t["off"] < end or not t["nbytes"]
                or t["off"] + t["nbytes"] > tok):
            raise ValueError("duplicate or overlapping LR01 tensor")
        names.add(name)
        end = t["off"] + t["nbytes"]
        if name.startswith("loopres."):
            if (expected.get(name) != t["shape"] or t["type"] != 0 or
                    t["nbytes"] != 4 * math.prod(t["shape"])):
                raise ValueError(f"invalid router tensor {name}")
            router_bytes += t["nbytes"]
    if not expected.keys() <= names or not {"lm_head.weight", "embed_tokens.weight"} <= names:
        raise ValueError("missing LR01 router or base tensors")
    return dict(tag="LR01", validation="schedule-and-router-directory", executable=False,
                execution_status="not-validated",
                note="Offline inspection does not validate payloads or grant executable status.",
                schedule=graph["schedule"], router_tensors=len(expected), router_bytes=router_bytes,
                stored_tensors=count, source=graph["source"], revision=graph["revision"])


def vk_decode_rows(path, t, r0, r1):
    """Rows [r0, r1) of one .vklm tensor -> float32 [n, cols] (raw block formats of convert.py)."""
    shape = t["shape"]
    cols = shape[-1] if shape else 0
    qt = t["type"]
    rb = cols * (8 if qt == 3 else 4 if qt == 0 else 2 if qt == 4 else 1) if qt in (0, 3, 4) else vk_row_bytes(qt, cols)
    if qt in (40, 41, 42):
        import convert as C
        t0 = r0 & ~3
        t1 = (r1 + 3) & ~3
        with open(path, "rb") as f:
            f.seek(t["off"] + t0 * rb)
            raw = C.unrepack_raw(f.read((t1 - t0) * rb), qt, cols)
        a = np.frombuffer(raw, np.uint8).reshape(t1 - t0, rb)[r0 - t0:r1 - t0]
        qt = {40: 1, 41: 2, 42: 9}[qt]
    else:
        with open(path, "rb") as f:
            f.seek(t["off"] + r0 * rb)
            raw = f.read((r1 - r0) * rb)
        a = np.frombuffer(raw, np.uint8).reshape(r1 - r0, rb)
    if qt == 0:
        return np.frombuffer(raw, np.float32).reshape(r1 - r0, cols)
    if qt == 4:
        return np.frombuffer(raw, np.float16).reshape(r1 - r0, cols).astype(np.float32)
    if qt == 3:
        return np.frombuffer(raw, np.int64).reshape(r1 - r0, cols).astype(np.float64)
    nb = cols // QB
    d = a[:, :nb * 2].copy().view(np.float16).astype(np.float32)   # [n, nb]
    q = a[:, nb * 2:]
    if qt == 1:
        v = q.view(np.int8).reshape(r1 - r0, nb, QB).astype(np.float32)
    elif qt == 9:
        p = q.reshape(r1 - r0, nb, QB // 2).astype(np.uint8)
        v = KF4_VALUES[np.concatenate([p & 15, p >> 4], axis=-1)]
    elif qt == 8:
        p = q.reshape(r1 - r0, nb, QB // 2).astype(np.uint8)
        v = GR.KVALUES_IQ4NL[np.concatenate([p & 15, p >> 4], axis=-1)]
    elif qt == 2:
        p = q.reshape(r1 - r0, nb, QB // 2).astype(np.uint8)
        v = np.concatenate([p & 15, p >> 4], axis=-1).astype(np.float32) - 8.0
    elif qt in (6, 7):
        return vk_decode_asym(a, qt, cols)
    else:
        sys.exit("xray: cannot decode .vklm tensor type %d" % qt)
    return (v * d[..., None]).reshape(r1 - r0, cols)


def vk_decode_asym(a, qt, cols):
    """Rows of the Q3 / Q2A 3- / 2-bit format -> float32 (inverse of convert.quant_asym)."""
    rows, nb = a.shape[0], cols // QB
    head = a[:, :4].copy().view(np.float16).astype(np.float32)
    d = head[:, :1] * a[:, 4:4 + nb]
    m = head[:, 1:2] * a[:, 4 + nb:4 + 2 * nb]
    G = 96 if qt == 6 else 64
    g = a[:, 4 + 2 * nb:].reshape(rows, nb // 8, G)
    q = np.zeros((rows, nb // 8, 8, QB), np.uint8)
    for v in range(8):
        h, i = v & 1, v >> 1
        code = (g[..., 32 * h:32 * h + 32] >> (2 * i)) & 3
        if qt == 6:
            code = code | (((g[..., 64:96] >> v) & 1) << 2)
        j0 = 16 * h + 4 * i
        q[..., j0:j0 + 4] = code.reshape(rows, nb // 8, 8, 4)
    v = q.reshape(rows, nb, QB).astype(np.float32)
    return (v * d[..., None] - m[..., None]).reshape(rows, cols)


class VkSide:
    """One .vklm file as a diff/inspect source."""

    def __init__(self, path):
        self.path = path
        self.cfg, self.lt, self.dir = vk_meta(path)
        self.names = {t["name"]: t for t in self.dir}
        self.kind = "vklm"

    def rows_cols(self, t):
        shape = t["shape"]
        cols = shape[-1] if shape else 0
        qt = t["type"]
        if qt in (0, 3, 4):
            rb = cols * (8 if qt == 3 else 4 if qt == 0 else 2)
        else:
            rb = vk_row_bytes(qt, cols)
        return max(1, t["nbytes"] // rb), cols

    def tensor(self, name):
        t = dict(self.names[name])
        t["rows"], t["cols"] = self.rows_cols(t)
        return t

    def decode(self, name, r0, r1):
        t = self.names[name]
        return vk_decode_rows(self.path, t, r0, r1)


class GgSide:
    """One GGUF file (or shard set) as a diff/inspect source."""

    def __init__(self, path):
        self.path = path
        self.g = GR.MultiGGUF(path)   # auto-discovers *-00001-of-000NN.gguf siblings
        self.kind = "gguf"

    def tensor(self, name):
        t = self.g.tensors[name]
        return {"name": name, "type": t.qtype, "shape": list(t.shape), "nbytes": t.nbytes,
                "rows": t.rows, "cols": t.cols}

    def decode(self, name, r0, r1):
        return self.g.read(name, r0, r1)


def open_side(path):
    ident = identify(path)
    require_operation(ident, "xray")
    return GgSide(path) if ident.kind == "gguf" else VkSide(path)


def type_name(side, code):
    return VK_TYPES.get(code, (str(code),))[0] if side.kind == "vklm" else GR.NAMES.get(code, "t%d" % code)


def canonical(name, side):
    """Shared diff key: the GGUF tensor name both namings are folded onto ("" = unmappable)."""
    return name if side.kind == "gguf" else GR.vklm_to_gguf(name)


# ----------------------------------------------------------------------------- inspect / diff


def human(n):
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if n < 1024 or unit == "TiB":
            return "%.1f %s" % (n, unit)
        n /= 1024.0
    return "%.1f TiB" % n


def inspect(side, args):
    """Per-tensor name / shape / quant type / bytes + per-type memory footprint summary."""
    print("file   : %s (%s)" % (side.path, side.kind))
    total_bytes = 0
    total_params = 0
    per_type = {}
    if side.kind == "vklm":
        cfg = side.cfg
        print("cfg    : hidden %d, layers %d, vocab %d" % (cfg[0], cfg[1], cfg[2]))
    else:
        kv = side.g.kv
        arch = kv.get("general.architecture", "?")
        n_shards = len(side.g.shards)
        print("gguf   : %s, version %d, shards %d" % (arch, side.g.version, n_shards))
        for k in ("general.name", "general.quantization_version", arch + ".block_count",
                  arch + ".embedding_length", arch + ".expert_count"):
            if k in kv:
                print("         %s = %s" % (k, kv[k]))
    entries = []
    for name in (side.names if side.kind == "vklm" else side.g.tensors):
        t = side.tensor(name)
        rows, cols = t.get("rows"), t.get("cols")
        nbytes = t["nbytes"]
        params = math.prod(t["shape"]) if t["shape"] else 0
        total_bytes += nbytes
        total_params += params
        info = per_type.get(t["type"], [0, 0, 0])
        per_type[t["type"]] = [info[0] + 1, info[1] + params, info[2] + nbytes]
        entries.append((name, type_name(side, t["type"]), t["shape"], rows, cols, nbytes, params))
    print()
    print("tensors: %d | params %.3f M | bytes %s" % (len(entries), total_params / 1e6, human(total_bytes)))
    print("%-48s %-8s %-18s %10s %10s" % ("tensor", "type", "shape", "bytes", "rows x cols"))
    for name, tn, shape, rows, cols, nbytes, params in entries:
        print("%-48s %-8s %-18s %10s %8d x %-7d" % (name[:48], tn, str(list(shape))[:18], human(nbytes), rows, cols))
    print()
    print("memory, per quant type:")
    print("%-10s %8s %14s %10s %8s %12s" % ("type", "tensors", "params", "bytes", "share", "bytes/param"))
    for code in sorted(per_type, key=lambda c: -per_type[c][2]):
        cnt, params, nbytes = per_type[code]
        tn = type_name(side, code)
        bpp = nbytes / params if params else 0.0
        print("%-10s %8d %14.3f M %10s %7.1f%% %12.3f" %
              (tn, cnt, params / 1e6, human(nbytes), 100.0 * nbytes / total_bytes, bpp))
    return {"kind": "inspect", "file": side.path, "format": side.kind, "tensors": len(entries),
            "params": total_params, "bytes": total_bytes,
            "per_type": {type_name(side, c): dict(count=v[0], params=v[1], bytes=v[2]) for c, v in per_type.items()}}


def diff(side_a, side_b, args):
    """Decode shared tensors of both files and report max abs / relative drift + RMSE."""
    canon_a, canon_b = {}, {}
    unmapped = []
    for name in (side_a.names if side_a.kind == "vklm" else side_a.g.tensors):
        c = canonical(name, side_a)
        if c:
            canon_a[c] = name
        else:
            unmapped.append((side_a.kind, name))
    for name in (side_b.names if side_b.kind == "vklm" else side_b.g.tensors):
        c = canonical(name, side_b)
        if c:
            canon_b[c] = name
        else:
            unmapped.append((side_b.kind, name))
    for kind, name in unmapped:
        print("note: unmapped %s tensor excluded from diff (never silently dropped): %s" % (kind, name))
    shared = sorted(set(canon_a) & set(canon_b))
    if args.names:
        wanted = [n for n in shared if any(n == w or n.startswith(w) for w in args.names)]
        if not wanted:
            sys.exit("xray: no shared tensor matches %s" % ", ".join(args.names))
        shared = wanted
    if not shared:
        sys.exit("xray: the two files share no diffable tensors")
    print("diff   : %s (reference) vs %s" % (side_b.path, side_a.path))
    print("shared : %d tensors%s; unmatched on A: %d, on B: %d (different names on the two sides)"
          % (len(shared), ", max %d elements decoded per tensor" % args.max_elems,
             sum(1 for c in canon_a if c not in canon_b), sum(1 for c in canon_b if c not in canon_a)))
    print()
    print("%-44s %-7s %-7s %10s %10s %10s %10s   %s" %
          ("tensor", "A:type", "B:type", "max|diff|", "mean|diff|", "RMSE", "rel(RMSE)", "verdict"))
    rows_out = []
    overall = {"tensors": 0, "identical": 0, "worst_rel": 0.0, "worst": ""}
    for c in shared:
        ta = side_a.tensor(canon_a[c])
        tb = side_b.tensor(canon_b[c])
        if tuple(ta["shape"]) != tuple(tb["shape"]):
            print("%-44s shape mismatch: %s vs %s - skipped" % (c[:44], ta["shape"], tb["shape"]))
            rows_out.append({"tensor": c, "skipped": "shape_mismatch"})
            continue
        rows, cols = ta["rows"], ta["cols"]
        if not rows or not cols:
            print("%-44s zero-size tensor - skipped" % c[:44])
            rows_out.append({"tensor": c, "skipped": "zero_size"})
            continue
        rows_to = min(rows, max(1, args.max_elems // cols))
        sabs = ssq = sref = maxabs = 0.0
        nn = 0
        chunk = max(1, (args.max_elems // cols) if cols else 1)
        for r0 in range(0, rows_to, chunk):
            r1 = min(rows_to, r0 + chunk)
            a = side_a.decode(canon_a[c], r0, r1).astype(np.float64).ravel()
            b = side_b.decode(canon_b[c], r0, r1).astype(np.float64).ravel()
            d = a - b
            maxabs = max(maxabs, float(np.abs(d).max()))
            sabs += float(np.abs(d).sum()); ssq += float((d * d).sum()); sref += float((b * b).sum())
            nn += d.size
        rel = math.sqrt(ssq / sref) if sref > 1e-30 else 0.0
        rmse = math.sqrt(ssq / nn) if nn else 0.0
        mae = sabs / nn if nn else 0.0
        if maxabs == 0.0:
            verdict = "IDENTICAL"
        elif rel < 1e-3:
            verdict = "negligible"
        elif rel < 1e-2:
            verdict = "quant drift"
        elif rel < 5e-2:
            verdict = "high drift"
        else:
            verdict = "DIVERGENT"
        tn_a = type_name(side_a, ta["type"]); tn_b = type_name(side_b, tb["type"])
        cut = " (capped)" if rows_to < rows else ""
        print("%-44s %-7s %-7s %10.3g %10.3g %10.4g %10.4g   %s%s" %
              (c[:44], tn_a, tn_b, maxabs, mae, rmse, rel, verdict, cut))
        overall["tensors"] += 1
        overall["identical"] += 1 if maxabs == 0.0 else 0
        if rel > overall["worst_rel"]:
            overall["worst_rel"], overall["worst"] = rel, c
        rows_out.append({"tensor": c, "a_type": tn_a, "b_type": tn_b, "shape": ta["shape"],
                         "elements": nn, "max_abs": maxabs, "mean_abs": mae, "rmse": rmse,
                         "rel_rmse": rel, "capped": rows_to < rows, "verdict": verdict})
    print()
    print("summary: %d tensors (%d identical), worst rel(RMSE) %.4g (%s); rel = RMSE / reference RMS"
          % (overall["tensors"], overall["identical"], overall["worst_rel"], overall["worst"]))
    print("reference = second file (B), decoded to float32; A:type/B:type are the stored quant types")
    return {"kind": "diff", "a": side_a.path, "b": side_b.path, "tensors": rows_out,
            "identical": overall["identical"], "worst_rel": overall["worst_rel"],
            "unmapped_reported": [x[1] for x in unmapped]}


def inspect_dense_layout(path):
    """Read the bounded v3 report and cross-check it against actual file rows."""
    import convert as C

    def json_unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate key in embedded dense layout report")
            result[key] = value
        return result

    def importance_scores(d, name, role, cols, src_type, layers, expected_samples):
        coverage = d.get("coverage")
        samples = d.get("samples")
        match = C.DENSE_PILOT_NAME.fullmatch(name)
        if (coverage not in ("covered", "covered-zero", "missing")
                or type(samples) is not int
                or samples != (0 if coverage == "missing" else expected_samples)
                or (samples and (match is None or int(match[1]) >= layers))
                or d.get("reason") != C.dense_pilot_reason(role, cols, src_type, coverage)):
            raise ValueError("invalid dense importance coverage or policy scope: " + name)
        if d["reason"] != "calibrated" or role not in ("gate", "up"):
            if "weighted_sse" in d:
                raise ValueError("unexpected dense importance reconstruction errors: " + name)
            return None
        scores = d.get("weighted_sse")
        if (not isinstance(scores, dict) or scores.keys() != {"q2a", "q3"}
                or any(type(err) is not float or not math.isfinite(err) or err < 0 for err in scores.values())
                or (src_type == C.T_Q3 and scores["q3"] != 0.0)):
            raise ValueError("invalid dense importance reconstruction errors: " + name)
        return scores

    with open(path, "rb") as f:
        h, entries, extent = C.dense_pilot_directory(f, output=True)
        by_name = {e[0]: e for e in entries}
        marker = by_name.pop(C.DENSE_PILOT_META, None)
        nh = C.DENSE_PILOT_HEAD.size
        if (marker is None or marker[1] != C.T_I64 or len(marker[2]) != 1
                or not nh < marker[4] <= nh + C.DENSE_PILOT_MAX_REPORT + 7):
            raise ValueError("missing or invalid dense layout marker")
        f.seek(marker[3])
        magic, schema, mode, amount = C.DENSE_PILOT_HEAD.unpack(C.dense_pilot_read_exact(f, nh))
        modes = {v: k for k, v in C.DENSE_PILOT_MODES.items()}
        if (magic != b"VDENSE01" or schema != 1 or mode not in modes or not 0 < amount <= C.DENSE_PILOT_MAX_REPORT
                or marker[4] != nh + amount + (-amount % 8)):
            raise ValueError("invalid dense layout report header")
        raw = C.dense_pilot_read_exact(f, amount)
        if any(C.dense_pilot_read_exact(f, -amount % 8)):
            raise ValueError("nonzero dense layout report padding")
        report = json.loads(raw.decode("ascii"), object_pairs_hook=json_unique_pairs)
    if (not isinstance(report, dict) or report.get("schema") != "vkllm-dense-layout-1"
            or report.get("native_version") != C.DENSE_PILOT_VERSION or report.get("layout") != modes[mode]
            or not isinstance(report.get("decisions"), list) or len(report["decisions"]) != len(by_name)):
        raise ValueError("dense layout report schema or tensor count does not agree with native file")
    layout = modes[mode]
    expected_samples = None
    if layout == "importance":
        method = report.get("calibration_method")
        window, windows = report.get("calibration_window"), report.get("calibration_windows")
        if (report.get("importance_policy") != {"max_q2a_to_q3_sse_ratio": C.DENSE_PILOT_MAX_Q2A_ERROR_RATIO}
                or type(method) is not int or method != 1
                or type(window) is not int or not 16 <= window <= 2048
                or type(windows) is not int or not 1 <= windows <= 512):
            raise ValueError("invalid dense importance policy or calibration dimensions")
        expected_samples = window * windows
    seen = set()
    file_payload = source_payload = calibrated = 0
    for d in report["decisions"]:
        if not isinstance(d, dict) or not isinstance(d.get("name"), str):
            raise ValueError("invalid dense layout decision record")
        name = d["name"]
        if name in seen or name not in by_name:
            raise ValueError("unknown or duplicate dense layout decision: " + name)
        seen.add(name)
        _, qt, shape, off, size = by_name[name]
        src_type = d.get("source_type")
        cols = shape[-1] if shape else 1
        rows = math.prod(shape[:-1])
        known = (C.T_F32, C.T_Q8, C.T_Q4, C.T_I64, C.T_F16, C.T_Q3, C.T_IQ4NL, C.T_KF4, C.T_RP_Q8, C.T_RP_Q4, C.T_RP_KF4)
        if (type(src_type) is not int or src_type not in known or d.get("shape") != list(shape)
                or d.get("final_type") != qt or d.get("packed_bytes") != size
                or d.get("source_packed_bytes") != rows * C.row_bytes(src_type, cols)
                or d.get("scale_bytes") != rows * C.dense_pilot_row_overhead(qt, cols)
                or d.get("source_scale_bytes") != rows * C.dense_pilot_row_overhead(src_type, cols)
                or d.get("additional_rounding") is not (src_type != qt and src_type != C.T_F32)):
            raise ValueError("dense layout report disagrees with directory: " + name)
        role = C.dense_pilot_role(name, h[7])
        chosen = d.get("reason") == "calibrated"
        scores = None
        if layout == "importance":
            scores = importance_scores(d, name, role, cols, src_type, h[7], expected_samples)
        if (chosen and (role is None or cols % 256 or src_type not in C.DENSE_PILOT_SOURCE
                        or qt != C.dense_pilot_type(layout, role, scores) or d.get("coverage") != "covered"
                        or type(d.get("samples")) is not int or d["samples"] <= 0)
                or (not chosen and src_type != qt)):
            raise ValueError("dense layout decision crosses its declared scope: " + name)
        d["source_encoding"] = VK_TYPES[src_type][0]
        d["actual_encoding"] = "q2a" if qt == C.T_Q2A else VK_TYPES[qt][0]
        d["actual_offset"] = off
        d["actual_packed_bytes"] = size
        file_payload += size
        source_payload += d["source_packed_bytes"]
        calibrated += chosen
    if layout == "importance" and not calibrated:
        raise ValueError("missing calibrated tensors in dense importance report")
    if (report.get("output_payload_bytes") != file_payload or report.get("source_payload_bytes") != source_payload
            or report.get("tokenizer_bytes") != h[5]):
        raise ValueError("dense layout report totals do not agree with directory")
    directory_bytes = len(entries) * struct.calcsize(C.DIR_FMT)
    report["actual_file_bytes"] = extent
    report["actual_directory_bytes"] = directory_bytes
    report["actual_embedded_report_bytes"] = marker[4]
    report["actual_non_payload_bytes"] = extent - file_payload
    report["actual_header_and_padding_bytes"] = extent - file_payload - marker[4] - directory_bytes - h[5]
    report["actual_quant_scale_bytes"] = sum(d["scale_bytes"] for d in report["decisions"])
    if layout == "importance":
        report["notes"] = ("X-ray checks the stored directory and report consistency. Verifying provenance or recomputing "
                           "reconstruction errors requires the source and calibration. Runtime speed and quality are unmeasured.")
    else:
        report["notes"] = "Source provenance is recorded, not reverified here; runtime speed and quality are unmeasured."
    return report


def main():
    ap = argparse.ArgumentParser(
        description=("Zero-GPU x-ray for .vklm / .gguf files: inspect tensor shapes, quant types and "
                     "memory footprint, or diff quantization drift between two files."),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""examples:
  python tools/xray.py model.vklm                       inspect one file (header, per-tensor table, memory summary)
  python tools/xray.py model.gguf                       inspect a GGUF; -00001-of-000NN.gguf shard sets are discovered automatically
  python tools/xray.py kf4.vklm q8.vklm                 diff: every shared tensor is decoded on both sides and compared
  python tools/xray.py q3.vklm base.gguf --names layers.0.mlp.down                   only tensors with that prefix
  python tools/xray.py a.vklm b.vklm --max-elems 8000000                            raise the per-tensor decode budget
  python tools/xray.py --types                          list the GGUF tensor types this tool decodes
""")
    ap.add_argument("files", nargs="*", metavar="FILE",
                    help="one file = inspect, two files = diff (.vklm and/or .gguf, any mix)")
    ap.add_argument("--names", "--name", "-n", nargs="+", metavar="N",
                    help="diff mode: only tensors whose canonical (GGUF) name equals N or starts with N; without it every shared tensor is compared")
    ap.add_argument("--max-elems", type=int, default=4000000, metavar="N",
                    help="diff mode: decode at most N elements per tensor (default 4000000, ~16 MB float32 per side)")
    ap.add_argument("--types", action="store_true",
                    help="print the GGUF quantization types this tool decodes and their block layouts, then exit")
    ap.add_argument("--json", action="store_true", help="also print the inspect/diff result as one JSON document (last line of stdout, after the human summary)")
    ap.add_argument("--dense-layout", action="store_true",
                    help="verify and print native v3 pilot per-tensor decisions and actual byte totals")
    ap.add_argument("--identify", action="store_true",
                    help="identify package format using at most 16 header bytes; do not read directories or payloads")
    ap.add_argument("--loopres-layout", action="store_true",
                    help="offline v6 schedule/router metadata check; does not validate or authorize execution")
    args = ap.parse_args()
    if args.loopres_layout:
        if len(args.files) != 1 or args.types or args.names or args.dense_layout or args.identify:
            ap.error("--loopres-layout requires one native v6 file and no other operations")
        try:
            print(json.dumps(inspect_loopres(args.files[0]), indent=2))
        except (OSError, ValueError, RecursionError, struct.error) as e:
            ap.error(str(e))
        return
    if args.identify:
        if len(args.files) != 1 or args.types or args.names or args.dense_layout:
            ap.error("--identify requires exactly one file and no inspect/diff options")
        ident = identify(args.files[0])
        print(json.dumps(dict(vars(ident), validation="header-only"), ensure_ascii=True))
        sys.exit(0 if ident.state == "recognized" else 1)
    if args.dense_layout:
        if len(args.files) != 1 or args.types or args.names:
            ap.error("--dense-layout requires one native v3 file and no diff/type options")
        try:
            require_operation(identify(args.files[0]), "dense-layout")
            print(json.dumps(inspect_dense_layout(args.files[0]), ensure_ascii=True, indent=2))
        except (OSError, ValueError, MemoryError, struct.error, RecursionError) as e:
            ap.exit(1, "xray dense layout: %s\n" % e)
        return
    if args.types:
        print("GGUF quant types decoded by tools/gguf_read.py:")
        for code, (bv, bb) in sorted(GR.BLOCK.items()):
            print("  %-8s id %2d: %d values / %d bytes per block" % (GR.NAMES[code], code, bv, bb))
        return
    if not 1 <= len(args.files) <= 2:
        ap.error("give one file to inspect or two files to diff")
    try:
        for path in args.files:
            require_operation(identify(path), "xray")
        sides = [open_side(path) for path in args.files]
    except (OSError, ValueError, OverflowError, struct.error) as e:
        ap.error(str(e))
    side_a = sides[0]
    if len(args.files) == 1:
        result = inspect(side_a, args)
    else:
        side_b = sides[1]
        result = diff(side_a, side_b, args)
    if args.json:
        print(json.dumps(result, default=str))


if __name__ == "__main__":
    main()
