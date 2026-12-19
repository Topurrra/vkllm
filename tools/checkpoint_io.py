"""Bounded identity and exact tensor inventory checks for pinned checkpoints."""
import hashlib
import json
import math
import os
import struct


def verify_stream(src, namespace, size, digest):
    """Verify the entire open file in bounded chunks and rewind on success."""
    if size is not None and os.fstat(src.fileno()).st_size != size:
        raise ValueError(f"{namespace}: wrong file size")
    src.seek(0)
    sha = hashlib.sha256()
    for data in iter(lambda: src.read(8 << 20), b""):
        sha.update(data)
    if sha.hexdigest() != digest:
        raise ValueError(f"{namespace}: checkpoint SHA-256 mismatch")
    src.seek(0)


def verify_file(path, digest, size=None):
    with open(path, "rb") as src:
        verify_stream(src, path, size, digest)


def _unique(pairs):
    d = {}
    for key, value in pairs:
        if key in d:
            raise ValueError("duplicate checkpoint metadata key")
        d[key] = value
    return d


def checked_tensors(path, expected, dtype):
    """Strict safetensors subset for trained adapters. No allocation from a tensor shape."""
    elem_size = {"F32": 4, "BF16": 2, "F16": 2}[dtype]
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError(f"{path}: short safetensors prefix")
        n, = struct.unpack("<Q", prefix)
        if not 2 <= n <= min(8 << 20, size - 8):
            raise ValueError(f"{path}: invalid safetensors header size")
        header = json.loads(f.read(n).decode("utf-8"), object_pairs_hook=_unique)
    if not isinstance(header, dict):
        raise ValueError(f"{path}: expected a tensor directory")
    header.pop("__metadata__", None)
    if header.keys() != expected.keys():
        missing = sorted(expected.keys() - header.keys())[:3]
        extra = sorted(header.keys() - expected.keys())[:3]
        raise ValueError(f"{path}: tensor coverage mismatch, missing={missing}, extra={extra}")
    ranges = []
    for name, shape in expected.items():
        item = header[name]
        if (not isinstance(item, dict) or item.get("dtype") != dtype or item.get("shape") != shape
                or any(type(d) is not int or d <= 0 for d in item["shape"])):
            raise ValueError(f"{path}: expected {name} {dtype} {shape}")
        offsets = item.get("data_offsets")
        if (not isinstance(offsets, list) or len(offsets) != 2 or
                not all(type(x) is int for x in offsets) or
                offsets[1] - offsets[0] != math.prod(shape) * elem_size):
            raise ValueError(f"{path}: invalid tensor extent for {name}")
        ranges.append(offsets)
    end = 0
    for start, stop in sorted(ranges):
        if start != end or stop > size - n - 8:
            raise ValueError(f"{path}: gap, overlap or out-of-bounds tensor")
        end = stop
    if end != size - n - 8:
        raise ValueError(f"{path}: unclaimed tensor data")
    return header, 8 + n
