"""Change the precision of a .vklm model file you already have, without downloading the
original weights again. Typical use: make a smaller, faster 4-bit version of a model that
was converted with the default 8-bit settings.

    python tools\\requant.py qwen3.5-4b.vklm qwen3.5-4b-q4.vklm --dense q4

Options (only the parts you name are changed; everything else is copied as it is):
  --dense   q4|q8|q3   dense weights (in a dense model like Qwen3.5-4B: nearly all of them); q3 = the asymmetric 3-bit blocks of --experts q3, used only where the width is a multiple of 256 (else q4)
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
import argparse, os, struct, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert as C  # noqa: E402

QNAMES = {"q4": C.T_Q4, "q8": C.T_Q8, "q3": C.T_Q3, "q2": C.T_Q2A, "kf4": C.T_KF4}
EXPERT_CHOICES = list(QNAMES) + ["iq2_mix"]
TNAMES = {C.T_F32: "f32", C.T_Q8: "q8", C.T_Q4: "q4", C.T_I64: "i64", C.T_F16: "f16", C.T_Q3: "q3", C.T_Q2A: "q2", C.T_KF4: "kf4"}


def dequant(raw, qtype, cols):
    """Rows of the engine's 8/4-bit format -> float32 [rows, cols]."""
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="existing .vklm file")
    ap.add_argument("dst", help="new .vklm file")
    ap.add_argument("--dense", choices=("q4", "q8", "q3"))
    ap.add_argument("--experts", choices=EXPERT_CHOICES)
    ap.add_argument("--imatrix", help="expert input importance file (vkllm --imatrix-out)")
    ap.add_argument("--engram", choices=("q4", "q8"))
    ap.add_argument("--columns", action="store_true", help="add column copies for input skipping")
    ap.add_argument("--lora", metavar="FILE", action="append", default=[], help="merge this LoRA adapter (.safetensors with lora_A / lora_B); repeatable")
    ap.add_argument("--lora-alpha", type=float, help="lora_alpha (default: adapter_config.json next to the adapter, else its metadata, else r)")
    ap.add_argument("--lora-allow-unmatched", action="store_true", help="only warn about adapter modules that match no tensor")
    args = ap.parse_args()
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

    def new_type(name, qt, cols=None):
        cat = category(name)
        if iq2 and cat == "experts" and qt in (C.T_Q8, C.T_Q4, C.T_KF4):
            if not name.startswith("layers."):
                return qt                                   # the MTP layer keeps its precision
            l = int(name.split(".")[1])
            if l < 2 or l >= NL - 2:
                return qt                                   # first and last 2 layers keep their precision
            return C.T_Q2A if "gate_up" in name else C.T_Q3
        nt = target[cat] if cat in target and qt in (C.T_Q8, C.T_Q4, C.T_KF4, C.T_Q3) else qt
        if nt == C.T_Q3 and cat == "dense" and cols is not None and cols % 256:   # q3 needs whole groups of 8 blocks (256 weights)
            print("note: %s is %d wide (not a multiple of 256), stored as q4 instead of q3" % (name, cols), flush=True)
            nt = C.T_Q4
        return nt

    def new_size(name, qt, shape, nb):
        cols = shape[-1]
        nt = new_type(name, qt, cols)
        if nt == qt:
            return nb
        return nb // C.row_bytes(qt, cols) * C.row_bytes(nt, cols)

    eng = [e for e in entries if category(e[0]) == "engram"]
    w = C.Writer(args.dst, new_size(*eng[0][:3], eng[0][4]) if eng else 0)
    total = sum(e[4] for e in entries)
    done = 0
    for name, qt, shape, off, nb in entries:
        cols = shape[-1]
        nt = new_type(name, qt, cols)
        is_eng = category(name) == "engram"
        if not is_eng:   # tensors are written one after another, 64-byte aligned
            w.end = (w.end + 63) // 64 * 64
            start = w.end
        else:
            start = w.engram_off
        f.seek(off)
        rb_in = C.row_bytes(qt, cols) if qt != C.T_I64 else cols * 8
        rows = nb // rb_in
        step = max(1, (64 << 20) // rb_in)   # ~64 MB at a time
        pos = start
        merged = name in lora
        if merged:   # W + alpha/r * B A on the dequantized weight, encoded at the file's (or the requested) precision
            if nt not in (C.T_Q8, C.T_Q4, C.T_Q3, C.T_F32, C.T_F16):
                sys.exit("error: %s: cannot merge a LoRA into a tensor of this type" % name)
            out = C.encode(read_tensor(f, (name, qt, shape, off, nb), lora), nt)
            w.f.seek(pos); w.f.write(out); pos += len(out)
            step = rows + 1
        expert_asym = nt in (C.T_Q3, C.T_Q2A) and category(name) == "experts"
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
        if nt != qt:
            print("  %-60s %s -> %s%s" % (name[:60], TNAMES[qt], TNAMES[nt], " + LoRA" if merged else ""), flush=True)
        elif nb > (256 << 20):
            print("  %-60s copied" % name[:60], flush=True)
    if args.columns:
        add_columns(f, w, entries, target.get("dense"), lora)
    f.close()
    w.finish(cfg, lt, eps, theta, tok)
    if lora:
        print("LoRA: %d tensors merged" % len(lora))
    print("done: %s (%.2f GB, was %.2f GB) in %.0f s" % (args.dst, os.path.getsize(args.dst) / 1e9,
                                                       os.path.getsize(args.src) / 1e9, time.time() - t0))


if __name__ == "__main__":
    main()
