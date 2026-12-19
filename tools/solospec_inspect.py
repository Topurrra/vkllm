#!/usr/bin/env python3
"""Offline structural admission check for NVIDIA Nemotron 3.5 Lightning SoloSpec.

This checks metadata and streams the files for hashing. It never executes pickle,
materializes model tensors, downloads files, edits a model, or grants inference eligibility.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__:
    from .checkpoint_io import verify_file, checked_tensors
    from .package_identity import header_identity
    from .text_pack import ENTRY, HEADER, LIGHTNING, MODELS
else:
    from checkpoint_io import verify_file, checked_tensors
    from package_identity import header_identity
    from text_pack import ENTRY, HEADER, LIGHTNING, MODELS

BASE_SIZE = 18_901_328_448
BASE_SHA256 = "f5ba01963fb8435f05c827875caab6559741c7369da1d8d1162f772ca0850a3c"
FILES = {
    "adapter_model.safetensors": "9790ef6b8ccc42b70e22ef8f7564dc792d60cba3aa5123636eecfca91353f891",
    "adapter_config.json": "95add979173f61b5517c2dcdd32f5787cc48efbf97daa3551892531214d550c8",
    "tree_head/model.safetensors": "d1725e29e3c245a0f58fe89258920977f3fe2176bed3f71bc6d07a9bc0010afd",
    "solospec_config.json": "170fb03e745aadddc46a6779d034a288874d38927b8702bcfbc8f47867fde69c",
}
MAMBA = {0, 2, 4, 7, 9, 11, 14, 16, 18, 21, 23, 25, 28, 30, 32, 35, 37, 39, 41, 44, 46, 48, 50}
ATTN = {5, 12, 19, 26, 33, 42}
BASE_REVISION = "bee7596271d1495f6992ae224aefde4410e816b8"
PEFT_REVISION = "cc84af2fe71647d87f4486c064f320e1e7535243"  # adapter's recorded base revision


def expected_adapter() -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for layer in sorted(MAMBA):
        for proj, ashape, bshape in (("in_proj", [512, 2688], [10304, 512]),
                                     ("out_proj", [512, 4096], [2688, 512])):
            for side, shape in (("A", ashape), ("B", bshape)):
                out[f"base_model.model.model.layers.{layer}.mixer.{proj}.lora_{side}.weight"] = shape
    for layer in sorted(ATTN):
        for proj, bdim in (("q_proj", 4096), ("k_proj", 256), ("v_proj", 256), ("o_proj", 2688)):
            for side, shape in (("A", [512, 4096] if proj == "o_proj" else [512, 2688]), ("B", [bdim, 512])):
                out[f"base_model.model.model.layers.{layer}.mixer.{proj}.lora_{side}.weight"] = shape
    return out


SCORER = {
    "M.weight": [512, 512], "T": [7, 21, 20], "Wh.weight": [512, 2688],
    "Wm.weight": [32, 512], "Wu.weight": [512, 2688], "Wv.weight": [512, 2688],
    "alpha": [7], "bn": [7], "eq": [7], "g": [7, 512], "gh": [7, 512],
    "log_a": [7], "mk_in.weight": [512, 20], "mlp.0.bias": [512],
    "mlp.0.weight": [512, 123], "mlp.2.bias": [22], "mlp.2.weight": [22, 512],
    "q.weight": [1, 42], "w.weight": [1, 2688],
}


def check_base_header(path: Path) -> None:
    with path.open("rb") as stream:
        raw = stream.read(HEADER.size)
    identity = header_identity(raw)
    if len(raw) != HEADER.size or identity.version != 4 or identity.tag != "Lightning":
        raise ValueError("expected a native v4 Lightning model")
    _, _, family, count, stride, _, _, _, _, size, payload, revision = HEADER.unpack(raw)
    if ((family, revision.decode("ascii"), count, payload) != MODELS[LIGHTNING]
            or revision != BASE_REVISION.encode("ascii") or stride != ENTRY.size or size != BASE_SIZE):
        raise ValueError("unrecognized Lightning base layout or conversion revision")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifact", type=Path, required=True, help="Offline NVIDIA SoloSpec artifact directory")
    ap.add_argument("--base", type=Path, required=True, help="Converted .vklm base artifact")
    args = ap.parse_args()
    try:
        check_base_header(args.base)
        # Do the full base hash only after the much smaller artifacts agree.
        for rel, digest in FILES.items():
            path = args.artifact / rel
            verify_file(path, digest)
            print(f"PASS file SHA256: {rel}")
        checked_tensors(args.artifact / "adapter_model.safetensors", expected_adapter(), dtype="F32")
        print("PASS shapes/dtype adapter_model.safetensors: complete (140 F32 tensors)")
        checked_tensors(args.artifact / "tree_head/model.safetensors", SCORER, dtype="F32")
        print("PASS shapes/dtype tree_head/model.safetensors: complete (19 F32 tensors)")
        peft = json.loads((args.artifact / "adapter_config.json").read_text(encoding="utf-8"))
        if (peft.get("r") != 512 or peft.get("lora_alpha") != 1024 or
                peft.get("revision") != PEFT_REVISION or
                peft.get("base_model_name_or_path") != LIGHTNING or peft.get("peft_type") != "LORA"):
            raise ValueError("PEFT rank/alpha/base model/revision identity mismatch")
        print(f"PASS PEFT config: rank=512 alpha=1024 base={LIGHTNING} revision={PEFT_REVISION}")
        config = json.loads((args.artifact / "solospec_config.json").read_text(encoding="utf-8"))
        policy = {"mask_token_id": 18, "carry_top_k": 8, "block_size": 32, "moe_routing": "shared",
                  "moe_top_k": 6, "litetree_enabled": True, "litetree_num_drafts": 7, "litetree_num_candidates": 20}
        if any(config.get(k) != v for k, v in policy.items()):
            raise ValueError("SoloSpec draft, routing or scorer policy mismatch")
        print("PASS SoloSpec policy: mask=18 carry=8 block=32 shared MoE, LiteTree 7 x 20")
        base = args.base
        verify_file(base, BASE_SHA256, size=BASE_SIZE)
        print(f"PASS base identity: {base} ({BASE_SIZE} bytes, pinned SHA256)")
        print("RESULT: offline artifact binding only; COMPLETE for pinned files and shape inventory; NOT inference-eligible.")
        return 0
    except (OSError, ValueError) as exc:
        print(f"FAIL CLOSED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
