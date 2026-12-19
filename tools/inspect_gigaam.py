#!/usr/bin/env python3
"""Inspect a local snapshot of the GigaAM release pinned by AI-Guide."""

import argparse
import hashlib
import json
from pathlib import Path

from speech_metadata import read_safetensors_header, safetensors_schema_sha256


MODEL = "ai-sage/GigaAM-Multilingual-v2"
REVISION = "c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8"
CONFIG_SHA256 = "a5d0b02874ba2956558a43a230b74faa71ae4dc491c26b68caf4f6c3cc862dda"
E2E_TOKENIZER_SHA256 = "3b049685e51a893350452f31613b47f4bd7640857f53facdf32266de82df3c0a"
RAW_TOKENIZER_SHA256 = "c51fe228b747218891e3facdaeda12957065f4238452c377f38f76d3c2d4c423"
VAD_CONFIG_SHA256 = "a2668614c2e0f8385115b6676c10c4cc02eb105bec4b4982582c56838c4b1141"


def verify_file(path: Path, expected_sha256: str) -> str:
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"{path}: SHA-256 does not match the pinned revision")
    return actual


def inspect_weights(path: Path, *, size: int, schema: str, sha256: str, full: bool) -> dict:
    if path.stat().st_size != size:
        raise ValueError(f"{path}: file size does not match the pinned revision ({size} bytes)")
    tensors = read_safetensors_header(path)
    fingerprint = safetensors_schema_sha256(tensors)
    if fingerprint != schema:
        raise ValueError(f"{path}: tensor names, dtypes or shapes differ from the pinned revision")
    return {
        "size_bytes": size,
        "tensor_count": len(tensors),
        "dtypes": sorted({tensor["dtype"] for tensor in tensors.values()}),
        "schema_sha256": fingerprint,
        "file_sha256": verify_file(path, sha256) if full else None,
    }


def inspect(folder: Path, verify_weights: bool) -> dict:
    config_path = folder / "config.json"
    config_sha256 = verify_file(config_path, CONFIG_SHA256)
    config = json.loads(config_path.read_bytes())["cfg"]
    assets = {
        "config.json": config_sha256,
        "e2e_tokenizer.model": verify_file(folder / "e2e_tokenizer.model", E2E_TOKENIZER_SHA256),
        "model.safetensors": inspect_weights(
            folder / "model.safetensors",
            size=1574765402,
            schema="544a2e05e734627c3e2cc5a71ed8cc2ef542a5f921cc0b0f55eecef2ce3ec8a7",
            sha256="1ea6b24faa308791b02e6916450a63b2a2ff401a7d890e08deaf34fc2acfe869",
            full=verify_weights,
        ),
    }
    raw_tokenizer = folder / "raw_tokenizer.model"
    if raw_tokenizer.exists():
        assets[raw_tokenizer.name] = verify_file(raw_tokenizer, RAW_TOKENIZER_SHA256)
    vad_config, vad_weights = folder / "vad_config.json", folder / "vad.safetensors"
    if vad_config.exists() or vad_weights.exists():
        assets[vad_config.name] = verify_file(vad_config, VAD_CONFIG_SHA256)
        assets[vad_weights.name] = inspect_weights(
            vad_weights,
            size=5378188,
            schema="bbec944aaecabc88bd59d9f6ed2b9adb27a144a7ee7060741967103ddee273f6",
            sha256="fd8dfeba717992416d7f76689977c4ae9e9cc99737c1853ed625355b9f2bf692",
            full=verify_weights,
        )

    encoder = config["encoder"]
    e2e = config["heads"]["e2e"]
    return {
        "model": MODEL,
        "revision": REVISION,
        "status": "assets_validated",
        "vkllm_inference_supported": True,
        "native_scope": "GA01 after conversion, one explicit ka/en/ru span, e2e head, experimental",
        "assets": assets,
        "sample_rate": config["preprocessor"]["sample_rate"],
        "mel_features": config["preprocessor"]["features"],
        "encoder": {
            "architecture": encoder["_target_"],
            "layers_per_stack": [int(value) for value in encoder["num_encoder_layers"].split(",")],
            "stack_widths": [int(value) for value in encoder["encoder_dim"].split(",")],
            "stack_downsampling": [int(value) for value in encoder["downsampling_factor"].split(",")],
        },
        "formatted_decoder": {
            "classes": e2e["decoder"]["num_classes"],
            "blank_id": e2e["decoder"]["num_classes"] - 1,
            "predictor_width": e2e["decoder"]["pred_hidden"],
            "max_symbols_per_frame": config["decodings"]["e2e"]["max_symbols_per_step"],
            "tokenizer": config["decodings"]["e2e"]["model_path"],
        },
        "language_tags": ["auto", *config["language_conditioning"]["languages"]],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="local directory containing the pinned snapshot files")
    parser.add_argument("--verify-weights", action="store_true", help="also hash the complete weight files")
    args = parser.parse_args()
    try:
        report = inspect(args.folder, args.verify_weights)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
