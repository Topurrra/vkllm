#!/usr/bin/env python3
"""Offline DeltaPack gate/up evidence collector for native .q4pc/.vklm weights.

This is a read-only screening tool, not a converter, runtime format, quality test,
or speed benchmark. It decodes one expert slice at a time using xray.py.
"""
import argparse
import json
import math
import os

import numpy as np

import xray


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", help="native .q4pc/.vklm model")
    p.add_argument("--layer", type=int, required=True, help="zero-based routed layer")
    p.add_argument("--ranks", default="8,16,32,64,128")
    p.add_argument("--max-experts", type=int, default=4,
                   help="maximum experts per group, also the default training prefix (default: 4)")
    p.add_argument("--experts", help="comma-separated unique expert IDs, up to --max-experts")
    p.add_argument("--heldout-experts", help="comma-separated held-out expert IDs, disjoint from --experts")
    p.add_argument("--max-elements", type=int, default=64_000_000,
                   help="refuse individual expert slices above this element count")
    p.add_argument("--max-working-bytes", type=int, default=2_000_000_000,
                   help="budget for estimated matrix arrays only, excluding LAPACK workspace and process overhead")
    a = p.parse_args()
    try:
        ranks = sorted(set(int(x) for x in a.ranks.split(",") if x.strip()))
    except ValueError:
        p.error("--ranks must be comma-separated positive integers")
    if not ranks or ranks[0] < 1 or a.max_experts < 2 or a.max_elements < 1 or a.max_working_bytes < 1:
        p.error("ranks must be positive, --max-experts at least 2, and caps positive")

    cfg, _, tensors = xray.vk_meta(a.model)
    if a.layer < 0 or a.layer >= cfg[1]:
        p.error("layer is outside model header bounds")
    candidates = [t for t in tensors if t["name"] == f"layers.{a.layer}.mlp.experts.gate_up_proj"]

    if len(candidates) != 1:
        p.error("could not uniquely locate routed gate_up_proj for requested layer")
    t = candidates[0]
    shape = t["shape"]
    if len(shape) != 3:
        p.error("expected native [experts, 2*intermediate, hidden] tensor")
    experts, outputs, inputs = map(int, shape)
    if (experts != cfg[12] or outputs != 2 * cfg[14] or inputs != cfg[0]
            or outputs < 2 or inputs < 1):
        p.error("gate/up tensor dimensions disagree with the MoE header or are invalid")
    qt = t["type"]
    if qt not in (0, 1, 2, 4, 6, 7, 8, 9) or (qt not in (0, 4) and inputs % xray.QB):
        p.error("unsupported gate/up encoding or invalid block width")
    if qt in (6, 7) and inputs % (8 * xray.QB):
        p.error("invalid asymmetric group width")
    if ranks[-1] > min(inputs, outputs):
        p.error("rank exceeds the smaller matrix dimension")
    top_k = int(cfg[13])
    if top_k < 1 or top_k > experts:
        p.error("header top-k is outside expert count")
    if outputs * inputs > a.max_elements:
        p.error("one expert slice exceeds --max-elements; explicitly raise cap or choose smaller layer")
    if not (0 <= int(t["off"]) and 0 <= int(t["nbytes"])):
        p.error("invalid tensor offset or size")
    file_size = os.path.getsize(a.model)
    if int(t["off"]) > file_size or int(t["nbytes"]) > file_size - int(t["off"]):
        p.error("tensor byte span exceeds file bounds")
    row_bytes = xray.vk_row_bytes(int(t["type"]), inputs)
    expected = experts * outputs * row_bytes
    if expected != int(t["nbytes"]):
        p.error("tensor encoded byte count disagrees with exact native row layout")
    ids = list(range(min(experts, a.max_experts)))
    if a.experts is not None:
        try:
            ids = [int(x) for x in a.experts.split(",")]
        except ValueError:
            p.error("--experts must be comma-separated integer IDs")
    sample = len(ids)
    if not 2 <= sample <= a.max_experts or len(set(ids)) != sample or min(ids) < 0 or max(ids) >= experts:
        p.error("choose at least two distinct in-range expert IDs within --max-experts")
    heldout = []
    if a.heldout_experts is not None:
        try:
            heldout = [int(x) for x in a.heldout_experts.split(",")]
        except ValueError:
            p.error("--heldout-experts must be comma-separated integer IDs")
    if (len(set(heldout)) != len(heldout) or any(e < 0 or e >= experts for e in heldout)
            or set(ids) & set(heldout)):
        p.error("held-out IDs must be unique, in range, and disjoint from --experts")
    if len(heldout) > a.max_experts:
        p.error("held-out sample exceeds --max-experts")
    # Six float32 matrix equivalents cover the float64 mean accumulator,
    # decode buffers and residual/solver copies. Budget the encoded slice
    # separately. Vendor LAPACK scratch and Python overhead remain unknown.
    working_bytes = outputs * inputs * 4 * 6 + outputs * row_bytes
    if working_bytes > a.max_working_bytes:
        p.error(f"estimated matrix storage {working_bytes} bytes exceeds --max-working-bytes")

    def matrix(e):
        w = xray.vk_decode_rows(a.model, t, e * outputs, (e + 1) * outputs)
        if not np.isfinite(w).all():
            p.error(f"expert {e} contains nonfinite weights")
        return w

    # Exact stored projection bytes per expert come from native row encoding.
    expert_bytes = outputs * row_bytes
    base = np.zeros((outputs, inputs), dtype=np.float64)
    for e in ids:
        base += matrix(e)
    base /= sample
    base = base.astype(np.float32)
    errors = {r: {"train": [], "heldout": []} for r in ranks}
    for e in ids + heldout:
        w = matrix(e)
        norm = float(np.linalg.norm(w))
        if not math.isfinite(norm) or norm == 0:
            p.error(f"expert {e} has no finite nonzero reference norm")
        residual = w - base
        del w
        # Singular values suffice for optimal truncated-Frobenius residual error.
        if not np.isfinite(residual).all():
            p.error(f"expert {e} residual is not finite")
        try:
            singular = np.linalg.svd(residual, compute_uv=False).astype(np.float64)
        except np.linalg.LinAlgError:
            p.error(f"expert {e} SVD did not converge")
        if not np.isfinite(singular).all():
            p.error(f"expert {e} singular values are not finite")
        del residual
        group = "train" if e in ids else "heldout"
        for r in ranks:
            errors[r][group].append(float(np.linalg.norm(singular[r:])) / norm)

    # Estimates use the native tensor's actual quantized bytes as baseline. Proposed
    # base/factors assume F16 storage and omit directory/alignment/scale overhead.
    proposed_bytes_per_value = 2
    base_bytes = outputs * inputs * proposed_bytes_per_value
    rows = []
    for r in ranks:
        factor_bytes = r * (outputs + inputs) * proposed_bytes_per_value
        # For T tokens and N=T*k assignments: base once + k rank corrections.
        mac_ratio = (outputs * inputs + top_k * r * (inputs + outputs)) / (top_k * outputs * inputs)
        rows.append({
            "rank": r,
            "max_relative_frobenius_error": max(errors[r]["train"]),
            "mean_relative_frobenius_error": sum(errors[r]["train"]) / len(ids),
            "relative_error_by_expert": dict(zip(ids, errors[r]["train"])),
            "train_max_relative_frobenius_error": max(errors[r]["train"]),
            "train_mean_relative_frobenius_error": sum(errors[r]["train"]) / len(ids),
            "train_relative_error_by_expert": dict(zip(ids, errors[r]["train"])),
            "heldout_max_relative_frobenius_error": max(errors[r]["heldout"]) if heldout else None,
            "heldout_mean_relative_frobenius_error": sum(errors[r]["heldout"]) / len(heldout) if heldout else None,
            "heldout_relative_error_by_expert": dict(zip(heldout, errors[r]["heldout"])),
            "estimated_layer_bytes": base_bytes + experts * factor_bytes,
            "baseline_layer_bytes": experts * expert_bytes,
            "estimated_active_bytes_saved": top_k * expert_bytes - base_bytes - top_k * factor_bytes,
            "estimated_factor_bytes_per_expert_f16": factor_bytes,
            "base_estimated_bytes_f16": base_bytes,
            "estimated_active_bytes": base_bytes + top_k * factor_bytes,
            "baseline_active_bytes": top_k * expert_bytes,
            "estimated_mac_ratio": mac_ratio,
        })
    report = {
        "tool": "deltapack.py", "scope": "offline native gate/up evidence only",
        "model": a.model, "layer": a.layer, "tensor": t["name"],
        "native_type": int(t["type"]), "shape": shape,
        "experts_in_header": experts, "sampled_experts": sample, "sample_ids": ids,
        "train_expert_ids": ids, "heldout_expert_ids": heldout,
        "visible_working_set_estimate_bytes": working_bytes,
        "largest_rank_saving_active_bytes_f16": max(0, min(outputs, inputs,
            (top_k * expert_bytes - base_bytes - 1) // (top_k * (outputs + inputs) * proposed_bytes_per_value))),
        "top_k_from_header": top_k, "actual_encoded_bytes_per_expert": expert_bytes,
        "base": "mean of training expert matrices only; per-expert residual factors fitted separately",
        "rank_storage_assumption": "F16 factors/base; estimates omit metadata, scales, padding, alignment and scratch",
        "rows": rows,
        "limits": [
            "Errors compare low-rank reconstructions with decoded native quantized weights; no activation-weighted, SwiGLU, logit, task, perplexity, or routing quality evidence.",
            "Held-out IDs are excluded from the base only. Their own residual SVD is fitted to them. Factor rounding is excluded.",
            "Estimated matrix storage excludes solver workspace and process overhead. It is not a peak RSS guarantee.",
            "Byte/MAC estimates are gate/up projection screens, not whole-model traffic or speed; cache, prefill grouping and kernel costs are unknown.",
            "No down projection, hybrid/GPU/Ink path, conversion cost, peak RSS, or latency is measured.",
            "No runtime format, converted artifact, or inference behavior is produced; this is not a go decision.",
        ],
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
