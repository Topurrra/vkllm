#!/usr/bin/env python3
"""Offline reference for a *single ordinary target pass*, not an inference benchmark.

Reads only the VKLM header and tensor directory. No weights, devices, forecasts
from other machines, or calibration caches are opened. GB is decimal. Examples:

  python tools/ceiling.py MODEL.vklm --bw 14.4 --ctx 1024 4096 --kv q8
  python tools/ceiling.py MODEL.vklm --bw 14.4 --shortlist 1024 --json
  python tools/ceiling.py MODEL.vklm --bw 200 --pcie 12 --tflops 35.8

--bw, --pcie and --tflops are supplied assumptions, not measured by this tool.
--ctx counts visible positions INCLUDING the current row. Default: 4096, 32768,
131072 (scenarios, not a claim that the model supports those positions).
--shortlist K assumes the optional whole-vocabulary Q2 first pass plus K
native head rows. --selected-kv-tokens N specifies actual selected positions
in *eligible* full attention layers, not a page budget (default: dense).
--verify-rows N reports a separate expert-union range without guessing emitted
tokens. --expert-miss-fraction F is the portion crossing PCIe in the offload
scenario (default: 1); --storage-bytes B and --storage-gbps S describe
optional per-pass SSD traffic. No overlap assumption is silently baked in.

JSON schema vkllm.ceiling/v1: units, inputs, provenance, assumptions, unknowns,
model, weights, expert_union, contexts[], evidence. Each context contains a
traffic_bytes breakdown, working_state_bytes, bound_passes_s, separate
offload/storage scenarios and prefill. Null means unavailable, not zero.
Traffic = dense visits + routed slices + embedding/head + selected KV reads
and owner writes + recurrent read/write + indexed lookups. The in-memory
bound is BW/traffic conditional on one stream of each modeled byte from memory;
logical traffic is neither a hardware counter nor an unconditional roofline.
Prefill is a projection/attention FLOP proxy, not a calibrated latency.
For Qwen4 with multiple residual streams, each layer uses its own mixers;
the three final mixer tensors are read once for a scored target row, not
once per layer. The ordinary prefill proxy scores only the last prompt row.
"""
import argparse
if __package__:
    from .package_identity import header_identity, require_operation
else:
    from package_identity import header_identity, require_operation
import json
import math
import os
import re
import struct
from collections import Counter

VKLLM_MAGIC = b"VKLLM001"
Q4PC_MAGIC = b"QWEN4PC1"
HEADER_FMT = "<8sII3Q64i2f256s"   # src/model.h: VkllmHeader (magic, version, n_tensors, 3xQ, 64xi, 2xf, 256s)
DIR_FMT = "<96sII4QQQ"            # src/model.h: VkllmTensor (name, type, ndim, shape[4], offset, nbytes)

# cfg indices, in the order of the C_* enum in src/model.h
C_HIDDEN, C_LAYERS, C_VOCAB, C_HEADS, C_KV_HEADS, C_HEAD_DIM, C_ROT_DIM = list(range(7))
C_LIN_NK, C_LIN_NV, C_LIN_DK, C_LIN_DV, C_CONV_K = list(range(7, 12))
C_EXPERTS, C_TOPK, C_MOE_INTER, C_SHARED_INTER = list(range(12, 16))
C_HC, C_HC_RANK = 16, 17
C_PLE_LAYER, C_PLE_DIM, C_NGRAM, C_HEADS_PER_NGRAM, C_PLE_CONV_K, C_EOS = list(range(18, 24))
C_IDX_HEADS, C_IDX_DIM, C_IDX_BUDGET, C_IDX_RATIO = list(range(24, 28))
C_OUT_GATE_SIGMOID, C_NORM_TOPK = 28, 29
C_INTER = 30
C_MROPE_T, C_MROPE_H, C_MROPE_W = 31, 32, 33
C_MTP_LAYERS = 34
C_FAMILY = 35
C_IMG_TOKEN, C_VIS_START, C_VIS_END = 36, 37, 38
C_THINK_DEFAULT = 49
C_ROUTER, C_ROUTE_SCALE = 50, 51
C_JEV_SLOTS, C_JEV_TEMPLATE, C_JEV_SOFTCAP = 52, 53, 54
C_INK_LOOP_START, C_INK_LOOP_END = 55, 56
C_INK_PASSES, C_INK_GATE_RANK = 57, 58
C_INK_BLOCK, C_INK_SWA = 59, 60
C_INK_NREL, C_INK_EXTENT = 61, 62
C_INK_LOG_FLOOR = 63

FAMILIES = {0: "Qwen4", 1: "Qwen3.5/3.6", 2: "MiniCPM5", 3: "Inkling-2", 4: "Llama family"}
EMBED_NAMES = ("embed_tokens.weight", "embed.weight", "tok_embeddings.weight")
H2_TYPES = {1, 2, 6, 8, 9, 40, 41, 42}  # build_head2: Q8/Q4/Q3/IQ4NL/KF4 (+ repacked RP variants)
LAYER = re.compile(r"layers\.(\d+)\.(.+)")
GB = 10**9
HC_FINAL = "hyper_connection_mixer"
HC_BLOCKS = ("attn_hyper_connection", "mlp_hyper_connection")
HC_NORM = "hc_norm.weight"
HC_DOWN = "input_mix_weight_down.weight"
HC_UP = "input_mix_weight_up.weight"
HC_INJECT = "block_inject_weight.weight"


def hc_required(c):
    """Exact normalized VKLM names used by load_hc; MTP is a separate model path."""
    width = c[C_HC] * c[C_HIDDEN]
    rank = c[C_HC_RANK]
    # (rows, cols); None denotes an F32 scale vector consumed flat by hyper_in.
    base = {HC_NORM: (None, width), HC_DOWN: (rank, width), HC_UP: (width, rank)}
    required = {HC_FINAL + "." + suffix: dims for suffix, dims in base.items()}
    block = {**base, HC_INJECT: (c[C_HC], width)}
    for i in range(c[C_LAYERS]):
        for prefix in HC_BLOCKS:
            for suffix, dims in block.items():
                required["layers.%d.%s.%s" % (i, prefix, suffix)] = dims
    return required


def hc_shape_ok(tensor, dims):
    kind, shape, size = tensor
    rows, cols = dims
    if not shape or min(shape) <= 0 or size <= 0 or cols <= 0:
        return False
    if rows is None:
        return kind == 0 and math.prod(shape) == cols and size == 4 * cols
    # get_mat flattens leading axes and checks packed extent via qmat_row_bytes.
    if rows <= 0 or shape[-1] != cols or math.prod(shape[:-1]) != rows:
        return False
    if kind == 0 or kind == 4:               # F32 or F16
        rb = cols * (4 if kind == 0 else 2)
    else:
        nb, tail = divmod(cols, 32)
        if tail or (kind in (6, 7, 40, 41, 42) and nb % 8) or (kind in (40, 41, 42) and rows % 4):
            return False
        rb = {1: 2 * nb + cols, 2: 2 * nb + cols // 2, 8: 2 * nb + cols // 2,
              9: 2 * nb + cols // 2, 5: 2 * nb + ((nb + 3) // 4) * 32,
              6: 4 + 2 * nb + (nb // 8) * 96, 7: 4 + 2 * nb + (nb // 8) * 64,
              40: 2 * nb + cols, 41: 2 * nb + cols // 2, 42: 2 * nb + cols // 2}.get(kind)
    return rb is not None and size == rows * rb


class _TensorDirectory(dict):
    """Retain just enough location information to identify explicit tied head views."""
    def __init__(self):
        super().__init__()
        self.head_offsets = {}


def read_model(path):
    """Only read the directory after validating offsets against the real file."""
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        hs, ds = struct.calcsize(HEADER_FMT), struct.calcsize(DIR_FMT)
        prefix = f.read(16)
        require_operation(header_identity(prefix), "ceiling")
        raw = prefix + f.read(hs - len(prefix))
        if len(raw) != hs:
            raise ValueError("short VKLM header")
        magic, version, count, offset, _, _, *cfg, eps, theta, lt = struct.unpack(HEADER_FMT, raw)
        if magic not in (VKLLM_MAGIC, Q4PC_MAGIC) or version not in (1, 2):
            raise ValueError("unsupported VKLM magic or version")
        if not (0 < count <= 100000 and hs <= offset <= size - count * ds):
            raise ValueError("invalid tensor directory extent")
        f.seek(offset)
        ts = _TensorDirectory()
        for _ in range(count):
            raw = f.read(ds)
            if len(raw) != ds:
                raise ValueError("short tensor directory entry")
            name, kind, ndim, *shape, start, n = struct.unpack(DIR_FMT, raw)
            name = name.split(b"\0", 1)[0].decode("utf-8")
            if not name or name in ts or ndim > 4 or start > size - n:
                raise ValueError("invalid or duplicate tensor directory entry: " + name)
            ts[name] = (kind, tuple(shape[:ndim]), n)
            if name == "lm_head.weight" or name in EMBED_NAMES:
                ts.head_offsets[name] = start
    if not 0 < cfg[C_LAYERS] <= len(lt):
        raise ValueError("invalid layer count")
    return cfg, lt[:cfg[C_LAYERS]], ts, version


def row_bytes(t):
    if not t or len(t[1]) != 2 or min(t[1]) < 1 or t[2] == 0 or t[2] % t[1][0]:
        return None
    return t[2] // t[1][0]


def total(xs):
    xs = list(xs)
    return None if None in xs else sum(xs)


def rate(bw, n):
    return bw * GB / n if n and bw else None


def layer_layout(c, lt, ts, notes):
    """Visits, per-layer KV geometry, ownership and window from model_load/ink_load."""
    fam, nh = c[C_FAMILY], c[C_HEADS]
    gemma = fam == 4 and bool(c[C_INK_PASSES] & 2)
    shared = c[C_INK_NREL] if gemma else 0
    if not 0 <= shared <= len(lt):
        raise ValueError("invalid shared KV layer count")
    start, end, passes = (c[i] for i in (C_INK_LOOP_START, C_INK_LOOP_END, C_INK_PASSES))
    if fam == 3 and not (0 <= start < end <= len(lt) and 1 <= passes <= 8):
        raise ValueError("invalid Inkling loop metadata")
    last = {}
    layout = []
    for i, kind in enumerate(lt):
        rep = passes if fam == 3 and start <= i < end else 1
        is_att = fam == 3 or kind in (1, 2)
        sliding = (not kind) if fam == 3 else kind == 2
        window = c[C_INK_SWA] if sliding else 0
        hd, nk = c[C_HEAD_DIM], c[C_KV_HEADS]
        owner = not gemma or i < len(lt) - shared
        pre = "layers.%d.self_attn." % i
        if gemma:
            q, k = ts.get(pre + "q_proj.weight"), ts.get(pre + "k_proj.weight")
            hd = q[1][0] // nh if q and len(q[1]) == 2 and nh > 0 and not q[1][0] % nh else 0
            if owner:
                nk = k[1][0] // hd if hd and k and len(k[1]) == 2 and not k[1][0] % hd else 0
                last[sliding] = (hd, nk)
            else:
                ohd, nk = last.get(sliding, (0, 0))
                if hd != ohd:
                    nk = 0
        idx = c[C_IDX_HEADS] > 0 and pre + "indexer.index_qk_proj.weight" in ts
        if (fam not in FAMILIES or kind not in (0, 1, 2) or
                (is_att and (min(hd, nk, nh) <= 0 or (sliding and window <= 0))) or
                (gemma and not is_att)):
            notes.add("Unknown attention geometry or layer type; affected totals unavailable.")
            return None
        layout.append((rep, is_att, window, hd, nk, owner, idx))
    return layout


def weights(c, ts, layout, args, notes):
    """Named tensor buckets retain exact packed bytes, including quantization metadata."""
    raw, parts, unclassified = Counter(), {}, []
    body = routed = projection = expert_params = eng = side_embed = 0
    uncertain = False
    vocab, hidden, e, k = (c[i] for i in (C_VOCAB, C_HIDDEN, C_EXPERTS, C_TOPK))
    fraction = k / e if 0 < k <= e else (0 if e == 0 and k == 0 else None)
    first = next((name for name in EMBED_NAMES if name in ts), None)
    embed = ts.get(first)
    head = ts.get("lm_head.weight", embed)
    offsets = getattr(ts, "head_offsets", {})
    tied = embed is not None and ("lm_head.weight" not in ts or
           (first in offsets and offsets[first] == offsets.get("lm_head.weight") and head == embed))
    qwen4 = c[C_FAMILY] == 0
    multi_hc = qwen4 and c[C_HC] > 1
    required = hc_required(c) if multi_hc else {}
    missing = sorted(required.keys() - ts.keys())
    if qwen4 and not multi_hc and "norm.weight" not in ts:
        missing.append("norm.weight")
    hc_missing = bool(missing)
    invalid = []
    bad_routing = fraction is None
    if qwen4 and e > 0:
        for i in range(c[C_LAYERS]):
            pre = "layers.%d.mlp." % i
            group = tuple(pre + s for s in ("gate.weight", "experts.gate_up_proj", "experts.down_proj"))
            if any(name in ts for name in group):
                absent = [name for name in group if name not in ts]
                missing.extend(absent)
                bad_routing |= bool(absent)
    final_proj = 0
    for name, (_, shape, size) in ts.items():
        m = LAYER.fullmatch(name)
        i, sub = (int(m[1]), m[2]) if m else (-1, "")
        rep = layout[i][0] if layout and 0 <= i < len(layout) else 1
        if name in EMBED_NAMES:
            key = "embedding"
        elif name == "lm_head.weight":
            key = "embedding" if tied else "independent_head"
        elif name.startswith(("visual.", "vision.")):
            key = "vision_not_used"
        elif name.startswith(("mtp.", "draft.", "dflash.", "solospec.")):
            key = "draft_not_used"
        elif ".cols." in name or name.startswith(("jev.", "chat.")):
            key = "auxiliary_not_used"
        elif m and (not 0 <= i < c[C_LAYERS] or not layout):
            key = "unknown"; uncertain = True
        elif name in required:
            rows, _ = required[name]
            final = name.startswith(HC_FINAL + ".")
            key = ("final_hc_norm" if rows is None else "final_hc_projections") if final else "body_and_shared_experts"
            if not hc_shape_ok(ts[name], required[name]):
                invalid.append(name)
            body += size * rep
            if rows is not None:
                if final:
                    final_proj += math.prod(shape)  # regular prefill scores one final row
                else:
                    projection += math.prod(shape) * rep
        elif multi_hc and name == "norm.weight":
            key = "unused_single_stream_norm"   # mutually exclusive model_load branches
        elif qwen4 and (name.split(".", 1)[0] == HC_FINAL or sub.split(".", 1)[0] in HC_BLOCKS):
            # Do not let the generic layer classifier admit an unknown mixer suffix.
            suffix = (sub if m else name).split(".", 1)[-1]
            known = (HC_NORM, HC_DOWN, HC_UP, HC_INJECT) if m else (HC_NORM, HC_DOWN, HC_UP)
            if not multi_hc and suffix in known:
                key = "unused_hyper_connections"
            else:
                key = "unclassified"
                unclassified.append(name)
                uncertain = True
                notes.add("Unclassified tensor names: complete traffic bound withheld (see weights).")
        elif m and not layout[i][5] and sub.startswith(
                ("self_attn.k_proj.", "self_attn.v_proj.", "self_attn.k_norm.")):
            key = "unused_shared_kv_projection"
        elif ".mlp.experts." in name:
            key = "routed_experts"
            if (fraction is None or not e or len(shape) < 2 or min(shape) <= 0 or
                    shape[0] != e or size <= 0 or size % e):
                uncertain = True
                bad_routing = True
                notes.add("Routed tensors lack a uniform expert axis or valid top-k.")
            routed += size * rep
            expert_params += math.prod(shape) * rep
        elif ".ple.engram" in name:
            key = "engram_table"
            rb = row_bytes(ts[name])
            n = (c[C_NGRAM] - 1) * c[C_HEADS_PER_NGRAM]
            if rb is not None and n > 0:
                eng += rb * n * rep
            else:
                uncertain = True
        elif name == "embed_tokens_per_layer.weight":
            key = "per_layer_embedding_table"
            rb = row_bytes(ts[name])
            if rb is None:
                uncertain = True
            else:
                side_embed += rb
        elif name.startswith(("rope.", "ink.params")) or sub.startswith(("ple.layer_multipliers", "ple.head_offsets", "ple.head_vocab_sizes")):
            key = "setup_or_metadata"
        elif (m and sub.startswith(("self_attn.", "linear_attn.", "mlp.", "ple.", "attn_", "mlp_",
                                    "ffn_", "loop_", "per_layer_", "post_", "input_layernorm.", "layer_scalar"))) or name in ("norm.weight", "embed_norm.weight", "output_res_query.weight",
                             "per_layer_model_projection.weight", "per_layer_projection_norm.weight"):
            key = "body_and_shared_experts"
            body += size * rep
            # Shape counts, not packed bytes / nominal bit width. Only a matmul proxy.
            if len(shape) == 2 and (sub.endswith(".weight") or name == "per_layer_model_projection.weight"):
                projection += math.prod(shape) * rep
        else:
            key = "unclassified"; uncertain = True
            unclassified.append(name)
            notes.add("Unclassified tensor names: complete traffic bound withheld (see weights).")
        raw[key] += size
    if missing or invalid:
        uncertain = True
        notes.add("Required Qwen4 target metadata missing or inconsistent: see weights; complete bound withheld.")
    er, hr = row_bytes(embed), row_bytes(head)
    if (not er or not hr or vocab <= 0 or hidden <= 0 or
            min(embed[1][0], head[1][0]) < vocab or embed[1][1] != hidden or head[1][1] != hidden):
        er = hr = None
        notes.add("Embedding/head row size, vocabulary or hidden geometry unavailable.")
    shortlist = args.shortlist
    if shortlist is not None and shortlist > vocab:
        raise ValueError("shortlist exceeds vocabulary")
    short_ok = bool(shortlist and head and head[0] in H2_TYPES and hidden > 0 and hidden % 32 == 0)
    if shortlist and not short_ok:
        notes.add("Requested Q2 shortlist unsupported for this head; full-head fallback modeled.")
    nb = hidden // 32
    screen = vocab * (2 * nb + (nb + 3) // 4 * 32) if short_ok else 0
    # For a tied full sweep the looked-up row is already included. With a
    # shortlist the IDs are unknown: display the lookup separately, and flag it.
    if tied and short_ok:
        notes.add("Tied shortlist: input row counted separately; selected IDs/reuse unknown (at most one row overlaps).")
    invalid_routing = bad_routing or bool(e) != bool(routed)
    parts.update(body=body, routed_experts=(None if invalid_routing else (routed * k // e if e else 0)),
                 input_embedding=(0 if tied and not short_ok else er), per_layer_embedding=side_embed,
                 native_head=(hr * (shortlist if short_ok else vocab) if hr else None),
                 q2_head_screen=screen, engram_lookups=eng)
    if invalid_routing:
        uncertain = True
        notes.add("Incomplete expert routing metadata; aggregate unavailable.")
    if not layout or not body:
        uncertain = True
        notes.add("Missing or unrecognized active layer metadata.")
    if uncertain:
        parts["unresolved"] = None
    return (dict(directory_bytes=dict(raw), directory_payload_bytes=sum(raw.values()), tied_head=tied,
                 head_path="q2_screen_and_rescore" if short_ok else "full", active_expert_fraction=fraction,
                 routed_bytes_per_all_expert_visits=routed, unclassified_names=unclassified,
                 missing_required_names=missing, invalid_required_names=sorted(invalid),
                 final_hc_projection_params=(None if hc_missing or invalid else final_proj)),
            parts, None if uncertain else projection + (expert_params * k // e if e else 0))

def state_pass(c, layout, ctx, args, notes, has_engram):
    """Read each logical KV position once per layer, not once per query head."""
    keys = ("kv_read", "kv_write", "recurrent_read", "recurrent_write", "index_read", "index_write")
    if layout is None:
        return dict.fromkeys(keys), dict.fromkeys(("kv", "recurrent", "index")), None, None
    t = dict.fromkeys(keys, 0)
    mem = dict(kv=0, recurrent=0, index=0)
    fmt = args.kv
    ink = c[C_FAMILY] == 3
    if ink or any(a and hd % 64 for _, a, _, hd, _, _, _ in layout):
        fmt = "f16"
        if fmt != args.kv:
            notes.add("Runtime uses f16 KV for Inkling or attention head sizes not divisible by 64.")
    avg_attn = 0
    flops_available = True
    for rep, att, window, hd, nk, owner, indexed in layout:
        if not att:
            nkey, nv, dk, dv, kernel = (c[i] for i in (C_LIN_NK, C_LIN_NV, C_LIN_DK, C_LIN_DV, C_CONV_K))
            if min(nkey, nv, dk, dv, kernel) <= 0:
                notes.add("Recurrent geometry unavailable.")
                return dict.fromkeys(keys), dict.fromkeys(mem), fmt, None
            s = nv * dk * dv * 4
            chan = (2 * nkey * dk + nv * dv) * 4
            t["recurrent_read"] += rep * (s + min(ctx - 1, kernel - 1) * chan)
            t["recurrent_write"] += rep * (s + chan)
            # conv_slots in model.c: max(1,K-1) plus SPEC_MAX + 4 history.
            mem["recurrent"] += rep * (s + (max(1, kernel - 1) + 20) * chan)
            continue
        pos = min(ctx, window) if window else ctx
        if indexed:
            ratio, budget, dim = (c[i] for i in (C_IDX_RATIO, C_IDX_BUDGET, C_IDX_DIM))
            if min(ratio, dim) <= 0 or budget < ratio:
                notes.add("Sparse indexer ratio/budget/dimension unavailable.")
                return dict.fromkeys(keys), dict.fromkeys(mem), fmt, None
            groups, tail = divmod(ctx, ratio)
            if groups > budget // ratio:
                pos = (budget // ratio) * ratio + tail
                t["index_read"] += rep * groups * dim * 4
            # Raw index keys on every row; compress each finished group.
            t["index_write"] += rep * dim * 4
            if tail == 0:
                t["index_read"] += rep * ratio * dim * 4
                t["index_write"] += rep * dim * 4
            mem["index"] += rep * (ratio + 20 + ctx // ratio + 1) * dim * 4
            flops_available = False
        elif not window and not ink and args.selected_kv_tokens is not None:
            pos = min(ctx, args.selected_kv_tokens)
            notes.add("Selected KV positions are an explicit scenario; page scoring, SSD misses and envelope traffic are not inferred.")
        rb = {"f16": 2 * hd, "q8": hd + 2 * (hd // 32),
              "q4": hd // 2 + 4 * (hd // 32)}[fmt]
        kv = rep * 2 * nk * rb
        t["kv_read"] += pos * kv
        if owner:
            t["kv_write"] += kv
            mem["kv"] += ctx * kv
        if ink:
            # Four causal convolutions (K, V, attention output, FFN output).
            width = (2 * nk * hd + 2 * c[C_HIDDEN]) * 4
            prior = c[C_CONV_K] - 1
            if prior < 0:
                notes.add("Inkling convolution width unavailable.")
                return dict.fromkeys(keys), dict.fromkeys(mem), fmt, None
            mem["recurrent"] += rep * width * prior
            # Implementation uses a shifting window; count distinct history only.
            t["recurrent_read"] += rep * width * min(ctx - 1, prior)
            t["recurrent_write"] += rep * width if prior else 0
        # Mean attended positions over ordinary causal prefill of ctx fresh rows;
        # Quest token selection is decode-only. Ignore mask implementation overhead.
        w = min(ctx, window) if window else ctx
        mean_positions = w * (2 * ctx - w + 1) / (2 * ctx)
        avg_attn += rep * 4 * c[C_HEADS] * hd * mean_positions
    if has_engram:
        k, dil = c[C_PLE_CONV_K], c[C_NGRAM]
        width = c[C_HIDDEN] * max(1, c[C_HC]) * 4
        if k < 1 or dil < 1 or width <= 0:
            notes.add("Engram convolution ring geometry unavailable.")
            return dict.fromkeys(keys), dict.fromkeys(mem), fmt, None
        t["recurrent_read"] += width * min(k - 1, (ctx - 1) // dil)
        t["recurrent_write"] += width
        mem["recurrent"] += width * ((k - 1) * dil + 20)
    return t, mem, fmt, avg_attn if flops_available else None


def forecast(c, lt, ts, version, args):
    notes = set()
    layout = layer_layout(c, lt, ts, notes)
    inventory, base, proj = weights(c, ts, layout, args, notes)
    n, k = c[C_EXPERTS], c[C_TOPK]
    active_all = inventory["routed_bytes_per_all_expert_visits"]
    union = dict(rows=args.verify_rows, min_distinct_per_visit=None, max_distinct_per_visit=None,
                 min_bytes=None, max_bytes=None, observed_bytes=None)
    if not n and base["routed_experts"] == 0:
        union.update(min_distinct_per_visit=0, max_distinct_per_visit=0, min_bytes=0, max_bytes=0)
    elif layout and active_all and n and "unresolved" not in base and 0 < k <= n:
        hi = min(n, k * args.verify_rows)
        union.update(min_distinct_per_visit=k, max_distinct_per_visit=hi,
                     min_bytes=active_all * k // n, max_bytes=active_all * hi // n)
    rows = []
    for ctx in args.ctx:
        state, state_mem, fmt, attn_flops = state_pass(c, layout, ctx, args, notes,
                                                       bool(inventory["directory_bytes"].get("engram_table")))
        traffic = {**base, **state}
        traffic["sum"] = total(traffic.values())
        b = traffic["sum"]
        # Host/device routing is an extra link service, NOT a replacement for
        # device reads. No same-box RAM, storage or PCIe BW is added together.
        pcie_bytes = None
        if args.pcie:
            if args.expert_miss_fraction == 0:
                pcie_bytes = 0
            elif base["routed_experts"] is not None:
                pcie_bytes = base["routed_experts"] * args.expert_miss_fraction
        local_s = b / (args.bw * GB) if b else None
        bus_s = pcie_bytes / (args.pcie * GB) if pcie_bytes is not None else None
        storage_s = (0 if args.storage_bytes == 0 else
                     args.storage_bytes / (args.storage_gbps * GB)
                     if args.storage_gbps is not None and args.storage_bytes is not None else None)
        times = [local_s]
        if args.pcie:
            times.append(bus_s)
        if args.storage_bytes is not None or args.storage_gbps is not None:
            times.append(storage_s)
        complete = None not in times and local_s is not None
        stages = dict(local_s=local_s, pcie_bytes=pcie_bytes, pcie_s=bus_s,
                      storage_bytes=args.storage_bytes, storage_s=storage_s,
                      ideal_overlap_passes_s=(1 / max(times) if complete else None),
                      serialized_passes_s=(1 / sum(times) if complete else None))
        # Ordinary prefill asks for last-row logits: layer matrices run ctx times,
        # final_mix just once. Neither an MTP prediction nor all-row verification is assumed.
        f = (2 * proj + attn_flops if proj is not None and attn_flops is not None else None)
        if f is not None and inventory["final_hc_projection_params"]:
            f += 2 * inventory["final_hc_projection_params"] / ctx
        comp = (args.tflops * 10**12 / f if f and args.tflops else None)
        peak = {**state_mem, "extra_q2_head": base["q2_head_screen"]}
        peak.update(known_components_sum=total(peak.values()), process_peak_ram=None, peak_vram=None)
        peak["all_payloads_resident_plus_known_state_scenario"] = total(
            (peak["known_components_sum"], inventory["directory_payload_bytes"]))
        rows.append(dict(context_tokens=ctx, context_supported=None, effective_kv=fmt, traffic_bytes=traffic,
                         working_state_bytes=peak, bound_passes_s=rate(args.bw, b), stages=stages,
                         prefill=dict(projection_and_attention_flops_per_token=f, peak_proxy_tokens_s=comp,
                                      mfu_scenario_tokens_s=(args.mfu * comp if comp else None))))
    notes.update([
        "Ordinary text target; no MTP/draft/verification, input skipping, repack, multimodal or JEV decision head.",
        "One stream of active packed weights per layer visit, one distinct KV read per consumer and one write per owner. Caches, rereads, compute and synchronization may change actual time.",
        "KV length includes the new token. Working-state subtotal assumes one slot allocated at that context, not a prediction of RSS, VRAM, model context validity or fit.",
        "Prefill proxy counts matrix shape products and causal attention; norms, recurrence, non-matmul kernels, final head, transfers and launch costs are not calibrated.",
        "All dimensions use bytes; CLI bandwidth uses decimal GB/s, compute uses decimal TFLOPS. No profile, sample or device measurement was read.",
        "Unspecified storage/PCIe activity is unknown; in-memory scenario assumes resident weights. Staged scenario includes only explicitly modeled services; cache miss bursts, storage latency, host writes and actual overlap are unknown.",
        "Verify expert-union range assumes uniformly sized experts, one stream per distinct expert per visit; never multiply target pass/s by rows to infer accepted tokens/s."
    ])
    return dict(schema="vkllm.ceiling/v1",
                units=dict(traffic_bytes="B/target pass", working_state_bytes="B", bandwidth="decimal GB/s",
                           throughput="target passes/s; prefill proxies in tokens/s", time="s/pass"),
                inputs={k: v for k, v in vars(args).items() if k not in ("json", "model")},
                provenance=dict(model="VKLM header + tensor directory, no tensor payloads",
                                bandwidth="caller-supplied", compute="caller-supplied or unavailable",
                                traffic="static reference formulas; not observed"),
                assumptions=sorted(notes), unknowns=["validated maximum context", "runtime residency, scratch, peaks and sustained throughput",
                         "calibrated estimate, committed decode tok/s, prompt latency and history"],
                model=dict(name=os.path.basename(args.model), format_version=version,
                           family=FAMILIES.get(c[C_FAMILY], "unknown"), layers=len(lt),
                           physical_attention=(sum(a for _, a, *_ in layout) if layout else None),
                           logical_visits=(sum(x[0] for x in layout) if layout else None),
                           vocab=c[C_VOCAB], hidden=c[C_HIDDEN], experts=n, top_k=k),
                weights=inventory, expert_union=union, contexts=rows,
                evidence=dict(calibrated_tokens_s=None, observed_tokens_s=None, sample_count=0,
                              observation_date=None, spread=None, confidence="unvalidated scenario"))

def show(report):
    def val(x, scale=1):
        return "unknown" if x is None else "%.7g" % (x / scale)

    m = report["model"]
    print("model : %s | %s | %s physical layers | %s logical visits | hidden %s | vocab %s" %
          (m["name"], m["family"], m["layers"], val(m["logical_visits"]), m["hidden"], m["vocab"]))
    w = report["weights"]
    print("sizes : stored directory payloads (GB; not bytes/pass or process peak):")
    print("  " + ", ".join("%s=%s" % (k, val(v, GB)) for k, v in w["directory_bytes"].items()))
    print("head  : %s; tied=%s" % (w["head_path"], w["tied_head"]))
    for field in ("missing_required_names", "invalid_required_names", "unclassified_names"):
        if w[field]:
            print("  %s: %s" % (field, ", ".join(w[field])))
    u = report["expert_union"]
    print("MoE   : %s experts, top-%s; active fraction %s; %d verification row(s) need %s..%s GB routed weights per pass" %
          (m["experts"], m["top_k"], val(w["active_expert_fraction"]), u["rows"],
           val(u["min_bytes"], GB), val(u["max_bytes"], GB)))
    print("Decode ceiling, one ordinary target pass: assumed %.7g GB/s / modeled GB per pass." % report["inputs"]["bw"])
    print("  context   KV     GB/pass    passes/s    state subtotal GB (not peak)")
    for row in report["contexts"]:
        ctx, t, mem = row["context_tokens"], row["traffic_bytes"], row["working_state_bytes"]
        print("  %-9d %-5s %-10s %-11s %s" % (ctx, row["effective_kv"] or "?", val(t["sum"], GB),
                                                val(row["bound_passes_s"]), val(mem["known_components_sum"], GB)))
        print("    B/pass: " + ", ".join("%s=%s" % (k, val(v)) for k, v in t.items() if k != "sum"))
        print("    state B: " + ", ".join("%s=%s" % (k, val(v)) for k, v in mem.items() if k != "known_components_sum"))
        s = row["stages"]
        if report["inputs"]["pcie"] or report["inputs"]["storage_bytes"] is not None or report["inputs"]["storage_gbps"] is not None:
            print("    transfer: PCIe %s B; SSD %s B; serialized %s vs ideal-overlap %s passes/s" %
                  (val(s["pcie_bytes"]), val(s["storage_bytes"]), val(s["serialized_passes_s"]), val(s["ideal_overlap_passes_s"])))
        if report["inputs"]["tflops"]:
            p = row["prefill"]
            print("    prefill proxy: %s FLOP/token -> %s peak, %s at assumed MFU (tokens/s)" %
                  (val(p["projection_and_attention_flops_per_token"]), val(p["peak_proxy_tokens_s"]), val(p["mfu_scenario_tokens_s"])))
    if not report["inputs"]["tflops"]:
        print("Prefill compute rate unavailable: supply --tflops for the conditional proxy.")
    print("Calibrated / observed decode speed: unknown (0 samples).")
    print("Assumptions / limits:")
    for s in report["assumptions"]:
        print("  - " + s)


def main():
    ap = argparse.ArgumentParser(description="Offline VKLM per-pass traffic and theoretical ceilings; model is never run.")
    ap.add_argument("model", help="VKLM file; read only the header and directory")
    ap.add_argument("--bw", type=float, required=True, help="assumed sustained device memory bandwidth (decimal GB/s)")
    ap.add_argument("--pcie", type=float, default=0, help="PCIe GB/s in the optional expert-transfer scenario")
    ap.add_argument("--tflops", type=float, default=0, help="peak compute TFLOPS for the optional prefill proxy")
    ap.add_argument("--mfu", type=float, default=0.5, help="assumed fraction of peak compute (default: 0.5)")
    ap.add_argument("--ctx", type=int, nargs="+", default=[4096, 32768, 131072], help="visible positions, including current token")
    ap.add_argument("--kv", choices=("f16", "q8", "q4"), default="f16", help="requested KV format (default: f16)")
    ap.add_argument("--shortlist", type=int, help="two-step head: assume this many native candidate rows")
    ap.add_argument("--selected-kv-tokens", type=int, help="actual selected positions in eligible full-attention layers")
    ap.add_argument("--verify-rows", type=int, default=1, help="expert union only; no assumption about draft acceptance")
    ap.add_argument("--expert-miss-fraction", type=float, default=1.0, help="fraction of active expert bytes crossing PCIe")
    ap.add_argument("--storage-bytes", type=int, help="assumed streamed SSD bytes per target pass")
    ap.add_argument("--storage-gbps", type=float, help="assumed effective SSD GB/s; no assumption about page hits")
    ap.add_argument("--json", action="store_true", help="emit only a versioned JSON report on stdout")
    a = ap.parse_args()
    rates = [a.bw, a.pcie, a.tflops, a.mfu, a.expert_miss_fraction]
    if a.storage_gbps is not None:
        rates.append(a.storage_gbps)
    if (not all(math.isfinite(x) and 0 <= x < 1e100 for x in rates) or not a.bw or not 0 < a.mfu <= 1
            or a.expert_miss_fraction > 1 or a.storage_gbps == 0):
        ap.error("bandwidth must be positive, optional rates nonnegative, MFU in (0,1], and miss fraction in [0,1]")
    counts = a.ctx + [a.verify_rows] + [x for x in (a.shortlist, a.selected_kv_tokens) if x is not None]
    if any(not 1 <= x <= 2147483647 for x in counts) or (a.storage_bytes is not None and not 0 <= a.storage_bytes < 2**64):
        ap.error("context, rows and counts must be positive 32-bit integers; storage bytes must fit uint64")
    try:
        report = forecast(*read_model(a.model), a)
        if a.json:
            print(json.dumps(report, indent=2, allow_nan=False))
        else:
            show(report)
    except (OSError, ValueError, OverflowError) as exc:
        ap.exit(1, "ceiling.py: error: %s\n" % exc)


if __name__ == "__main__":
    main()
