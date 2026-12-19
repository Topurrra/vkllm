#!/usr/bin/env python3
"""Offline preflight for the pinned AI-Guide Georgian voice and its shared codec."""
import argparse
import json
from pathlib import Path
import sys

from speech_metadata import read_safetensors_header, safetensors_schema_sha256

VOICE_SCHEMA = "724b4ca1dddfbf2047cd7e5fd90f273721541ccfbe819f1e8b3457e012513c3e"
CODEC_SCHEMA = "29813355db3430a588711d4e55c35bc0cdd48b34b538c59a95b26cd8096f9235"


def require_config(path: Path, expected: dict) -> dict:
    if not 0 < path.stat().st_size <= 1 << 20:
        raise ValueError(f"invalid config length for {path}")
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict) or any(obj.get(k) != v for k, v in expected.items()):
        raise ValueError(f"unexpected component configuration in {path}")
    return obj


def inspect(voice: Path, codec: Path) -> None:
    conf = require_config(voice / "config.json", {
        "architectures": ["OmniVoice"], "model_type": "omnivoice",
        "audio_vocab_size": 1025, "audio_mask_id": 1024, "num_audio_codebook": 8,
    })
    llm = conf.get("llm_config")
    if not isinstance(llm, dict) or any(llm.get(key) != val for key, val in {
        "model_type": "qwen3", "hidden_size": 1024, "num_hidden_layers": 28,
        "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 128,
    }.items()):
        raise ValueError("unexpected OmniVoice language backbone")
    for name in ("tokenizer.json", "tokenizer_config.json"):
        path = voice / name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"missing {path}")
    require_config(codec / "config.json", {
        "model_type": "higgs_audio_v2_tokenizer", "sample_rate": 24000, "semantic_sample_rate": 16000,
    })
    require_config(codec / "preprocessor_config.json", {
        "feature_extractor_type": "DacFeatureExtractor", "sampling_rate": 24000, "hop_length": 960,
    })
    for directory, schema in ((voice, VOICE_SCHEMA), (codec, CODEC_SCHEMA)):
        tensors = read_safetensors_header(directory / "model.safetensors")
        if safetensors_schema_sha256(tensors) != schema:
            raise ValueError(f"unexpected tensor names, shapes or dtypes in {directory}")
        print(f"{directory}: {len(tensors)} tensor descriptors match")
    print("Georgian voice and codec metadata match. Payloads and synthesis quality are unverified.")
    print("Native OV01 supports short Georgian instructions after conversion. No reference voice.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path, help="AI-Guide voice-ka directory")
    parser.add_argument("--codec", type=Path, help="base voice/audio_tokenizer directory")
    args = parser.parse_args()
    try:
        inspect(args.model_dir, args.codec or args.model_dir / "audio_tokenizer")
    except (OSError, ValueError, RecursionError) as exc:
        print(f"OmniVoice preflight failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
