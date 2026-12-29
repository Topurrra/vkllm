"""Build the pinned Lightning tokenizer section. No model code or weights."""

import hashlib
import json
import struct
from pathlib import Path


_SPLIT = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
          r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
          r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")


def _classes() -> bytes:
    """Get the property sets from the same regex engine as HF Split.

    The build host's unicodedata can differ. Use complete contiguous runs,
    avoiding any dependency on whether offsets count bytes or code points.
    """
    try:
        from tokenizers import Regex
        from tokenizers.pre_tokenizers import Split
    except ImportError as exc:
        raise ValueError("Lightning conversion requires Hugging Face tokenizers") from exc

    table = bytearray(0x110000)
    for pattern, bits in ((r"[\p{Lu}\p{Lt}]+", 5), (r"\p{Ll}+", 6),
                          (r"[\p{Lm}\p{Lo}]+", 7), (r"\p{M}+", 3),
                          (r"\p{N}+", 8), (r"\s+", 16)):
        match = Split(Regex(pattern), behavior="removed", invert=True)
        for lo, hi in ((0, 0xD800), (0xE000, 0x110000)):
            for start in range(lo, hi, 4096):
                text = "".join(map(chr, range(start, min(hi, start + 4096))))
                for run, _ in match.pre_tokenize_str(text):
                    first = ord(run[0])
                    table[first:first + len(run)] = bytes([bits]) * len(run)
    if [table[ord(c)] for c in "Aa0 /\n"] != [5, 6, 8, 16, 0, 16]:
        raise ValueError("unsupported tokenizer regex behavior")
    return bytes(table)


def _byte_decoder():
    # Inverse of the ByteLevel alphabet, including invisible bytes.
    visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    decoder = {chr(i): i for i in visible}
    hidden = sorted(set(range(256)) - visible)
    decoder.update((chr(256 + i), b) for i, b in enumerate(hidden))
    return decoder


def _compile(spec) -> bytes:
    """Compile a parsed tokenizer spec to NLT1. All integer fields are little-endian."""
    model = spec["model"]
    vocab = model["vocab"]
    added = spec["added_tokens"]
    split, byte_level = spec["pre_tokenizer"]["pretokenizers"]
    if (spec["normalizer"] is not None or split["pattern"] != {"Regex": _SPLIT}
            or split["behavior"] != "Isolated" or split["invert"]
            or byte_level["add_prefix_space"] or byte_level["use_regex"]
            or not model["ignore_merges"] or len(vocab) != 131072 or len(added) != 1000):
        raise ValueError("unsupported Lightning tokenizer settings")

    decoder = _byte_decoder()
    pieces = [b""] * len(vocab)
    for text, token_id in vocab.items():
        pieces[token_id] = bytes(decoder[c] for c in text)
    # The first 1000 vocab entries double as added tokens. No normalization,
    # word-boundary checks or whitespace stripping. Only 12..17 are ordinary.
    for i, entry in enumerate(added):
        if (entry["id"] != i or entry["content"].encode() != pieces[i]
                or entry["special"] != (i < 12 or i > 17)
                or any(entry[k] for k in ("single_word", "lstrip", "rstrip", "normalized"))):
            raise ValueError("unsupported Lightning added token")

    # Offsets into the byte pool, then ids sorted by piece, then the byte pool.
    offsets = [0]
    for piece in pieces:
        offsets.append(offsets[-1] + len(piece))
    order = sorted(range(len(vocab)), key=pieces.__getitem__)
    # Sorted pairs permit a bounded binary search on the mapped section.
    merges = sorted((vocab[a], vocab[b], vocab[a + b], rank)
                    for rank, (a, b) in enumerate(model["merges"]))
    blob = bytearray(struct.pack("<4sIII", b"NLT1", len(vocab), offsets[-1], len(merges)))
    blob.extend(_classes())
    blob.extend(struct.pack(f"<{len(offsets)}I", *offsets))
    blob.extend(struct.pack(f"<{len(order)}I", *order))
    blob.extend(b"".join(pieces))
    for row in merges:
        blob.extend(struct.pack("<4I", *row))
    return bytes(blob)


def build_tokenizer(path: Path) -> bytes:
    """Compile the pinned Lightning tokenizer.json to NLT1."""
    with path.open("rb") as src:
        data = src.read(17_077_484 + 1)
    if len(data) != 17_077_484 or hashlib.sha256(data).hexdigest() != (
            "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7"):
        raise ValueError("expected the pinned Lightning tokenizer.json")
    return _compile(json.loads(data))


def build_tokenizer_compatible(path: Path) -> bytes:
    """Compile a Nemotron-family tokenizer.json that matches the NLT1 loader.

    Cascade-3 uses the same special-token ids as Lightning. The file hash is
    not pinned; the structural checks are the ones nl_token.c enforces.
    """
    with path.open("rb") as src:
        data = src.read(32 << 20)
    if len(data) >= 32 << 20:
        raise ValueError("tokenizer.json is larger than 32 MiB")
    return _compile(json.loads(data))
