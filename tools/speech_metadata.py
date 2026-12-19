"""Read local speech checkpoint metadata without loading tensor values."""

import hashlib
import json
from math import prod
import os
from pathlib import Path


# These speech checkpoints use byte-aligned data types.
_DTYPE_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
    "U32": 4, "I32": 4, "F32": 4,
    "U64": 8, "I64": 8, "F64": 8,
}
_MAX_HEADER_BYTES = 16 * 1024 * 1024


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate Safetensors header key {key!r}")
        result[key] = value
    return result


def read_safetensors_header(path: Path) -> dict[str, dict]:
    """Validate a Safetensors directory and return records indexed by tensor name."""
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        prefix = stream.read(8)
        header_size = int.from_bytes(prefix, "little")
        if len(prefix) != 8 or not 2 <= header_size <= min(_MAX_HEADER_BYTES, size - 8):
            raise ValueError(f"{path}: invalid Safetensors header length")
        header = stream.read(header_size)
    if len(header) != header_size or not header.startswith(b"{"):
        raise ValueError(f"{path}: invalid Safetensors header")
    try:
        tensors = json.loads(header.decode("utf-8"), object_pairs_hook=_unique_object)
    except (ValueError, RecursionError) as error:
        raise ValueError(f"{path}: invalid Safetensors JSON: {error}") from error
    metadata = tensors.pop("__metadata__", {})
    if not isinstance(metadata, dict) or any(not isinstance(value, str) for value in metadata.values()):
        raise ValueError(f"{path}: invalid Safetensors metadata")

    ranges = []
    payload_size = size - 8 - header_size
    for name, tensor in tensors.items():
        if not isinstance(tensor, dict) or tensor.keys() != {"dtype", "shape", "data_offsets"}:
            raise ValueError(f"{path}: invalid record for {name!r}")
        dtype, shape, offsets = tensor["dtype"], tensor["shape"], tensor["data_offsets"]
        if not isinstance(dtype, str) or dtype not in _DTYPE_BYTES:
            raise ValueError(f"{path}: unsupported dtype for {name!r}")
        if not isinstance(shape, list) or len(shape) > 64 or any(
            type(dim) is not int or not 0 <= dim < 2**63 for dim in shape
        ):
            raise ValueError(f"{path}: invalid shape for {name!r}")
        if not isinstance(offsets, list) or len(offsets) != 2 or any(
            type(offset) is not int for offset in offsets
        ):
            raise ValueError(f"{path}: invalid data offsets for {name!r}")
        start, end = offsets
        if not 0 <= start <= end <= payload_size or end - start != prod(shape) * _DTYPE_BYTES[dtype]:
            raise ValueError(f"{path}: invalid data extent for {name!r}")
        ranges.append((start, end))

    cursor = 0
    for start, end in sorted(ranges):
        if start != cursor:
            raise ValueError(f"{path}: Safetensors payload has a gap or overlap at offset {cursor}")
        cursor = end
    if cursor != payload_size:
        raise ValueError(f"{path}: Safetensors payload contains trailing bytes")
    return tensors


def safetensors_schema_sha256(tensors: dict[str, dict]) -> str:
    """Fingerprint tensor names, dtypes and shapes independently of file ordering."""
    schema = [[name, value["dtype"], value["shape"]] for name, value in sorted(tensors.items())]
    encoded = json.dumps(schema, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()
