#!/usr/bin/env python3
r"""Theoretical decode / prefill ceilings of a .vklm model from its header alone.

Reads the header and the tensor directory the way src/model.h and
tools/convert.py / tools/requant.py lay them out (no weights are loaded), and
combines them with a measured memory bandwidth (and optional compute) to print
the ceilings computed the way references/ceilings.md in the
inference-optimisation skill does. Every number is printed with the formula
behind it, so the results can be checked by hand.

Usage:
  python tools/ceiling.py MODEL.vklm --bw 200                # 200 GB/s memory bandwidth
  python tools/ceiling.py MODEL.vklm --bw 200 --tflops 35.8  # add prefill ceilings (peak TFLOPS)
  python tools/ceiling.py MODEL.vklm --bw 200 --pcie 12      # MoE experts over PCIe (offload)
  python tools/ceiling.py MODEL.vklm --bw 200 --ctx 4096 32768 131072 --kv q8

Arguments:
  MODEL.vklm        the model file (only the header + tensor directory are read)
  --bw GBPS         measured device memory bandwidth (required)
  --pcie GBPS       PCIe bandwidth: routed experts streamed over the bus when they are
                    not in device memory (adds the MoE-offload decode ceiling)
  --tflops N        measured peak compute (FP16/BF16 tensor cores): prints the prefill
                    ceilings; without it they are skipped
  --mfu F           practical fraction of peak FLOPs for prefill (default 0.5)
  --ctx N [N ...]   context lengths for the tables (default: 4096 32768 131072)
  --kv f16|q8|q4    KV cache format for the per-token KV bytes (default f16)

Formulas used (byte counts come straight from the file):
  decode_bpt   = dense_read + expert_bytes x (top_k / n_experts) + kv_per_token x context
  decode tok/s = bandwidth / decode_bpt
  offload tok/s = 1 / ((dense_read + kv_per_token x context) / bandwidth
                       + expert_bytes_per_token / pcie)
  flops_per_token(L) = 2 x active_params + 4 x attn_layers x heads x head_dim x L/2
  prefill tok/s = mfu x peak_flops / flops_per_token(L)
"""
import argparse
import struct
import sys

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

# tensor types written by tools/convert.py (T_*), src/model.h WT_* codes
# -> (name, bytes per parameter; the asymptotics without block scales)
TYPES = {0: ("f32", 4.0), 1: ("q8", 1.0), 2: ("q4", 0.5), 3: ("i64", 8.0),
         4: ("f16", 2.0), 6: ("q3", 0.375), 7: ("q2", 0.25), 8: ("iq4nl", 0.5), 9: ("kf4", 0.5)}
KV_BYTES = {"f16": 2.0, "q8": 1.0, "q4": 0.5}
FAMILIES = {0: "Qwen4", 1: "Qwen3.5/3.6", 2: "MiniCPM5"}
EMBED_NAMES = ("embed.weight", "embed_tokens.weight", "tok_embeddings.weight")


def fail(msg):
    print("ceiling.py: error: %s" % msg, file=sys.stderr)
    sys.exit(1)


def read_model(path):
    """Header + tensor directory of a .vklm file -> (cfg, layer_types, tensors).
    Tensors: dicts with name, type, shape, nbytes (the classification of
    model.c:model_file_info, minus the weight loading)."""
    with open(path, "rb") as f:
        hdr = f.read(struct.calcsize(HEADER_FMT))
        if len(hdr) < struct.calcsize(HEADER_FMT):
            fail("%s is not a .vklm file (short header)" % path)
        magic, version, n_tensors, dir_off, tok_off, tok_size, *cfg, eps, theta, lt =             struct.unpack(HEADER_FMT, hdr)
        if magic not in (VKLLM_MAGIC, Q4PC_MAGIC):
            fail("%s is not a .vklm file (magic %r)" % path)
        if n_tensors > 100000:
            fail("%s has an implausible tensor count (%d)" % (path, n_tensors))
        f.seek(dir_off)
        tensors = []
        for _ in range(n_tensors):
            raw = f.read(struct.calcsize(DIR_FMT))
            if len(raw) < struct.calcsize(DIR_FMT):
                fail("%s tensor directory ends early" % path)
            name, qt, ndim, shp0, shp1, shp2, shp3, _, nbytes = struct.unpack(DIR_FMT, raw)
            name = name.split(b"\0", 1)[0].decode("utf-8", "replace")
            shape = [shp0, shp1, shp2, shp3][:max(ndim, 0)]
            tensors.append({"name": name, "type": qt, "shape": shape, "nbytes": nbytes})
    return cfg, lt, tensors


def gb(n):
    return n / 1e9


def split_tensors(tensors):
    """Byte classes like model.c:model_file_info, plus the embedding and the LM head."""
    expert = engram = dense = visual = embed = head = 0.0
    for t in tensors:
        n = t["nbytes"]
        if ".mlp.experts." in t["name"]:
            expert += n
        elif ".ple.engram" in t["name"]:
            engram += n
        elif t["name"].startswith("visual."):
            visual += n
        elif t["name"] in EMBED_NAMES:
            embed += n
        elif t["name"] == "lm_head.weight":
            head += n
        else:
            dense += n
    return expert, engram, dense, visual, embed, head


def main():
    ap = argparse.ArgumentParser(description="Theoretical ceilings of a .vklm model from its header (formulas are printed with the numbers).",
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="Formulas:\n  decode tok/s = bandwidth / (dense_read + active_experts + kv_per_token x context)\n  prefill tok/s = mfu x peak_flops / (2 x active_params + 4 x layers x heads x head_dim x L/2)")
    ap.add_argument("model", help="the .vklm file (only the header and the tensor directory are read)")
    ap.add_argument("--bw", type=float, required=True, help="measured memory bandwidth, GB/s (required)")
    ap.add_argument("--pcie", type=float, default=0, help="PCIe bandwidth for offloaded experts, GB/s (0 = no offload row)")
    ap.add_argument("--tflops", type=float, default=0, help="measured peak compute, TFLOPS (0 = skip prefill ceilings)")
    ap.add_argument("--mfu", type=float, default=0.5, help="practical fraction of the peak for prefill (default 0.5)")
    ap.add_argument("--ctx", nargs="+", type=int, default=[4096, 32768, 131072], help="context lengths (default: 4096 32768 131072)")
    ap.add_argument("--kv", choices=("f16", "q8", "q4"), default="f16", help="KV cache format for the per-token KV bytes (default f16)")
    args = ap.parse_args()

    cfg, lt, tensors = read_model(args.model)
    hidden, layers, vocab = cfg[C_HIDDEN], cfg[C_LAYERS], cfg[C_VOCAB]
    heads, kv_heads, head_dim = cfg[C_HEADS], cfg[C_KV_HEADS], cfg[C_HEAD_DIM]
    experts, topk = cfg[C_EXPERTS], cfg[C_TOPK]
    expert, engram, dense, visual, embed, head = split_tensors(tensors)
    if not dense and not expert and not engram:
        fail("%s has no weights in its directory" % args.model)
    n_full = sum(1 for t in lt[:layers] if t in (1, 2))   # 1 = full, 2 = sliding-window attention; 0 = DeltaNet
    n_delta = layers - n_full
    fam = FAMILIES.get(cfg[C_FAMILY], "? (%d)" % cfg[C_FAMILY])

    print("model : %s" % args.model)
    print("family: %s | %d layers (%d full attention, %d DeltaNet/linear) | hidden %d | vocab %d | heads %d (kv %d, hd %d)"
          % (fam, layers, n_full, n_delta, hidden, vocab, heads, kv_heads, head_dim))
    if experts:
        print("MoE   : %d experts, top-%d | expert weights %.2f GB | active per token: %.2f GB x %d/%d = %.3f GB"
              % (experts, topk, gb(expert), gb(expert), topk, experts, gb(expert) * topk / experts))
    print("sizes : dense %.2f GB | experts %.2f GB | engram %.2f GB | embedding %.2f GB | lm_head %.2f GB | vision %.2f GB"
          % (gb(dense), gb(expert), gb(engram), gb(embed), gb(head), gb(visual)))

    kv_bpt = KV_BYTES[args.kv]
    kv_per_token = n_full * 2 * kv_heads * head_dim * kv_bpt
    print("KV    : %d full-attention layers x 2 x %d kv-heads x %d hd x %.3g B = %.0f bytes/token (%s)"
          % (n_full, kv_heads, head_dim, kv_bpt, kv_per_token, args.kv))

    # what one emitted token reads: all dense weights (attention + MLP + shared expert +
    # router + norms + the LM head), the active experts, the embedding row and the KV growth.
    # The embedding is read one row per token (negligible next to the rest); with tied
    # embeddings that tensor is also the head, so dense already covers it.
    dense_read = dense - (embed if head else 0)
    if head:
        print("decode: dense (incl. lm_head) minus the embedding is read per token: %.2f - %.2f = %.2f GB"
              % (gb(dense), gb(embed), gb(dense_read)))
    else:
        print("decode: dense weights are read per token (tied embedding = lm head): %.2f GB" % gb(dense_read))
    active_expert = expert * topk / experts if experts else 0
    if experts:
        print("decode: active experts per token: %.2f GB x %d/%d = %.3f GB" % (gb(expert), topk, experts, gb(active_expert)))

    print()
    print("Decode ceiling, single stream (measured bandwidth %.1f GB/s; tok/s = bandwidth / bytes_per_token):" % args.bw)
    print("  %9s  %12s  %12s" % ("context", "bytes/token", "tok/s"))
    for c in args.ctx:
        bpt = gb(dense_read) + gb(active_expert) + gb(kv_per_token * c)
        print("  %9d  %12.3f  %12.1f" % (c, bpt, args.bw / bpt))

    if experts and args.pcie > 0:
        print()
        print("MoE-offload decode, experts over PCIe at %.1f GB/s, the rest at %.1f GB/s:" % (args.pcie, args.bw))
        print("    tok/s = 1 / ((dense_read + kv_per_token x context) / bandwidth + active_experts / pcie)")
        print("  %9s  %12s  %12s  %12s" % ("context", "bytes local", "bytes PCIe", "tok/s"))
        for c in args.ctx:
            local = gb(dense_read) + gb(kv_per_token * c)
            pcie = gb(active_expert)
            print("  %9d  %12.3f  %12.3f  %12.1f" % (c, local, pcie, 1.0 / (local / args.bw + pcie / args.pcie)))

    if args.tflops > 0:
        def params_of(check):
            return sum(t["nbytes"] / TYPES.get(t["type"], (None, 2.0))[1] for t in tensors if check(t))
        # prefill flops: dense layers + the active experts; the embedding is a lookup and the
        # head is not used for prompt rows; MTP and vision do not run on prompt chunks either
        active_moe = lambda t: ".mlp.experts." in t["name"]
        dense_kept = lambda t: not (active_moe(t) or ".ple.engram" in t["name"] or t["name"].startswith("visual.")
                                    or t["name"].startswith("mtp.") or t["name"] in EMBED_NAMES
                                    or t["name"] == "lm_head.weight")
        dense_params = params_of(dense_kept)
        expert_params = params_of(active_moe)
        active_params = dense_params + (expert_params * topk / experts if experts else 0)
        print()
        print("Prefill ceiling (peak %.1f TFLOPS x %.2f practical; active params %.2f B):" % (args.tflops, args.mfu, active_params / 1e9))
        print("    flops_per_token(L) = 2 x active_params + 4 x attn_layers x heads x head_dim x L/2   (params as plain counts)")
        print("    tok/s(L) = mfu x peak_flops / flops_per_token(L)")
        print("  %9s  %12s" % ("context", "tok/s"))
        for c in args.ctx:
            linear = 2 * active_params
            attn = 4 * n_full * heads * head_dim * (c / 2)
            print("  %9d  %12.0f   (linear %.3g + attn %.3g flops per token)" % (c, args.mfu * args.tflops * 1e12 / (linear + attn), linear, attn))
    else:
        print()
        print("Prefill ceilings skipped: give --tflops N (measured peak compute) to see them.")

    print()
    print("Ceilings are theoretical: with measured bandwidth expect close to it; with measured peak")
    print("FLOPs expect about 50% of it for prefill (inference-optimisation-skill references/ceilings.md).")


if __name__ == "__main__":
    main()
