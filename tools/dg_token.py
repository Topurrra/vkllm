"""Compile the pinned DiffusionGemma text tokenizer into the DGT1 section."""

import hashlib
import json
import struct
from pathlib import Path


def build_tokenizer(path: Path) -> bytes:
    with path.open("rb") as src:
        data = src.read(32_169_626 + 1)
    if len(data) != 32_169_626 or hashlib.sha256(data).hexdigest() != (
            "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f"):
        raise ValueError("expected the pinned DiffusionGemma tokenizer.json")

    spec = json.loads(data)
    model = spec["model"]
    vocab = model["vocab"]
    if (len(vocab) != 262144 or model["ignore_merges"] or not model["byte_fallback"]
            or spec["normalizer"] != {"type": "Replace", "pattern": {"String": " "},
                                      "content": "\u2581"}
            or spec["pre_tokenizer"]["pattern"] != {"String": " "}
            or spec["post_processor"]["special_tokens"]):
        raise ValueError("unsupported DiffusionGemma tokenizer settings")
    if len(spec["added_tokens"]) != 24:
        raise ValueError("unexpected DiffusionGemma added tokens")
    for entry in spec["added_tokens"]:
        if (entry["id"] != vocab[entry["content"]] or not entry["special"]
                or any(entry[k] for k in ("single_word", "lstrip", "rstrip", "normalized"))):
            raise ValueError("unsupported DiffusionGemma added token")

    # Keep <0xNN> labels distinct from single-character pieces. Native decode
    # emits their bytes directly. Space and U+2581 normalize to the same id.
    pieces = [b""] * len(vocab)
    for text, token_id in vocab.items():
        pieces[token_id] = text.replace("\u2581", " ").encode("utf-8")
    if len(set(pieces)) != len(vocab) or b"" in pieces:
        raise ValueError("ambiguous DiffusionGemma vocabulary")
    offsets = [0]
    for piece in pieces:
        offsets.append(offsets[-1] + len(piece))
    order = sorted(range(len(vocab)), key=pieces.__getitem__)
    merges = sorted((vocab[a], vocab[b], vocab[a + b], rank)
                    for rank, (a, b) in enumerate(model["merges"]))

    # Same LE table layout as ref_bpe.h, without extra category tables.
    blob = bytearray(struct.pack("<4sIII", b"DGT1", len(vocab), offsets[-1], len(merges)))
    blob.extend(struct.pack(f"<{len(offsets)}I", *offsets))
    blob.extend(struct.pack(f"<{len(order)}I", *order))
    blob.extend(b"".join(pieces))
    for row in merges:
        blob.extend(struct.pack("<4I", *row))
    return bytes(blob)
