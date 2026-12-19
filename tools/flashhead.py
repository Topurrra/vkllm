"""Offline SoulX-FlashHead Lite / Pro checkpoint converter.

Both variants use the existing v5 package directory. Lite is FH01; Pro is
FH02 because its Wan DiT/VAE tensor contract differs from the LTX one.
"""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import pickle
import re
import struct
import tempfile
import zipfile

import numpy as np

FLASHHEAD_REPO = "Soul-AILab/SoulX-FlashHead-1_3B"
FLASHHEAD_REVISION = "74d81686a7bd750b276ec1ade295bc4077c5868a"
WAV2VEC_REPO = "facebook/wav2vec2-base-960h"
WAV2VEC_REVISION = "22aad52d435eb6dbaf354bdad9b0da84ce7d6156"

# (cache-relative path, exact byte size, LFS SHA-256, source format)
LITE_FILES = {
    "dit": ("flashhead/Model_Lite/diffusion_pytorch_model.safetensors", 6107542048,
            "aaf1cde6e80ca23f740aae236c47954249f65b151db133cc0f77d3a138ccdf6e", "safetensors"),
    "vae": ("flashhead/VAE_LTX/diffusion_pytorch_model.safetensors", 1676798532,
            "265ca87cb5dff5e37f924286e957324e282fe7710a952a7dafc0df43883e2010", "safetensors"),
    "wav": ("wav2vec/model.safetensors", 377607901,
            "8aa76ab2243c81747a1f832954586bc566090c83a0ac167df6f31f0fa917d74a", "safetensors"),
}
PRO_FILES = {
    "dit": ("flashhead/Model_Pro/diffusion_pytorch_model.safetensors", 6030864656,
            "e47e61b9023ea1aac60c0c0fff077289bc6cca443c71907e5a76a411480af250", "safetensors"),
    "vae": ("flashhead/VAE_Wan/Wan2.1_VAE.pth", 507609880,
            "38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981", "wan-pth"),
    "wav": LITE_FILES["wav"],
}
FILES_BY_VARIANT = {"lite": LITE_FILES, "pro": PRO_FILES}
# Keep the historical import for callers that mean the default Lite package.
FILES = LITE_FILES

HEADER = struct.Struct("<8sI4sIIQQ24x")
ENTRY = struct.Struct("<96sI6II")
LITE_COUNT = 1245
LITE_SCHEMA = 0x18222bc7a15dd380  # FNV-1a of sorted prefixed tensor names/ranks/shapes
PRO_COUNT = 1249
PRO_SCHEMA = 0x2677f3e284ad78de  # pinned Model_Pro + VAE_Wan + wav2vec2 header schema
SCHEMA = LITE_SCHEMA
BLOCK = 8 << 20
MAX_TENSOR_NAME = 96
MAX_PTH_METADATA = 1 << 20
STORAGE_RE = re.compile(r"[0-9]+\Z")


def _verify_source(src, namespace, size, digest):
    if os.fstat(src.fileno()).st_size != size:
        raise ValueError(f"{namespace}: wrong file size")
    sha = hashlib.sha256()
    while data := src.read(BLOCK):
        sha.update(data)
    if sha.hexdigest() != digest:
        raise ValueError(f"{namespace}: checkpoint SHA-256 mismatch")
    src.seek(0)


def _entry(namespace, key, dims, half):
    try:
        name = (namespace + "." + key).encode("ascii")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{namespace}: non-ASCII tensor name") from exc
    if (len(name) >= MAX_TENSOR_NAME or not 1 <= len(dims) <= 6
            or any(not isinstance(d, int) or isinstance(d, bool) or d <= 0 or d > 0xFFFFFFFF for d in dims)):
        raise ValueError(f"{namespace}: incompatible tensor {key}")
    narrow = bool(half and len(dims) >= 2)
    row = ENTRY.pack(name, len(dims), *(list(dims) + [0] * (6 - len(dims))), narrow)
    return row, narrow


def _safetensors_directory(src, namespace, size, digest, half):
    _verify_source(src, namespace, size, digest)
    length_data = src.read(8)
    if len(length_data) != 8:
        raise ValueError(f"{namespace}: short safetensors header")
    length, = struct.unpack("<Q", length_data)
    if not 0 < length <= MAX_PTH_METADATA:
        raise ValueError(f"{namespace}: invalid safetensors header length")
    try:
        meta = json.loads(src.read(length))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{namespace}: invalid safetensors header JSON") from exc
    if not isinstance(meta, dict):
        raise ValueError(f"{namespace}: invalid safetensors header object")
    meta.pop("__metadata__", None)
    data_start = length + 8
    data_size = size - data_start
    for key, desc in meta.items():
        if not isinstance(key, str) or not isinstance(desc, dict):
            raise ValueError(f"{namespace}: invalid tensor descriptor")
        dims = desc.get("shape")
        offsets = desc.get("data_offsets")
        if (desc.get("dtype") != "F32" or not isinstance(dims, list)
                or any(not isinstance(d, int) or isinstance(d, bool) or d <= 0 or d > 0xFFFFFFFF for d in dims)
                or not isinstance(offsets, list) or len(offsets) != 2
                or any(not isinstance(x, int) or isinstance(x, bool) for x in offsets)):
            raise ValueError(f"{namespace}: incompatible tensor {key}")
        start, end = offsets
        if (not 0 <= start < end <= data_size or end - start != 4 * math.prod(dims)):
            raise ValueError(f"{namespace}: invalid tensor extent {key}")
        row, narrow = _entry(namespace, key, dims, half)
        yield row, src, data_start + start, end - start, narrow


class _Storage:
    __slots__ = ("dtype", "key", "elements")

    def __init__(self, dtype, key, elements):
        self.dtype, self.key, self.elements = dtype, key, int(elements)


class _Tensor:
    __slots__ = ("storage", "offset", "shape", "stride")

    def __init__(self, storage, offset, shape, stride):
        self.storage = storage
        self.offset = int(offset)
        self.shape = tuple(int(x) for x in shape)
        self.stride = tuple(int(x) for x in stride)


def _rebuild_tensor(storage, offset, shape, stride, *_ignored):
    if not isinstance(storage, _Storage):
        raise pickle.UnpicklingError("tensor references an unsupported storage record")
    return _Tensor(storage, offset, shape, stride)


def _rebuild_parameter(tensor, *_ignored):
    if not isinstance(tensor, _Tensor):
        raise pickle.UnpicklingError("parameter references an unsupported tensor record")
    return tensor


class _RestrictedWanUnpickler(pickle.Unpickler):
    """Decode only the pinned Wan state-dict record types; never import torch."""

    _storage_types = {
        "FloatStorage": "F32",
        "HalfStorage": "F16",
        "BFloat16Storage": "BF16",
    }

    def find_class(self, module, name):
        if module == "collections" and name == "OrderedDict":
            from collections import OrderedDict
            return OrderedDict
        if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
            return _rebuild_tensor
        if module == "torch._utils" and name in ("_rebuild_parameter", "_rebuild_parameter_with_state"):
            return _rebuild_parameter
        if module == "torch" and name in self._storage_types:
            return name
        raise pickle.UnpicklingError(f"unsupported pickle global {module}.{name}")

    def persistent_load(self, pid):
        if (not isinstance(pid, tuple) or len(pid) != 5 or pid[0] != "storage"
                or pid[3] != "cpu" or not isinstance(pid[2], str)
                or not STORAGE_RE.fullmatch(pid[2])
                or not isinstance(pid[4], int) or isinstance(pid[4], bool) or pid[4] <= 0):
            raise pickle.UnpicklingError("unsupported PyTorch storage reference")
        storage_type = pid[1] if isinstance(pid[1], str) else getattr(pid[1], "__name__", "")
        dtype = self._storage_types.get(storage_type)
        if dtype is None:
            raise pickle.UnpicklingError(f"unsupported PyTorch storage type {storage_type}")
        return _Storage(dtype, pid[2], pid[4])


def _zip_member_data_offset(src, info, archive_size):
    if info.compress_type != zipfile.ZIP_STORED or info.flag_bits & 0x1:
        raise ValueError("Wan VAE storage must be unencrypted and uncompressed")
    src.seek(info.header_offset)
    header = src.read(30)
    if len(header) != 30:
        raise ValueError("short Wan VAE ZIP local header")
    sig, _ver, flags, method, _time, _date, _crc, _csize, _usize, name_len, extra_len = struct.unpack(
        "<4s5H3I2H", header)
    if sig != b"PK\x03\x04" or method != info.compress_type or flags != info.flag_bits:
        raise ValueError("invalid Wan VAE ZIP local header")
    local_name = src.read(name_len)
    if local_name.decode("utf-8") != info.filename:
        raise ValueError("Wan VAE ZIP member name mismatch")
    src.seek(info.header_offset + 30 + name_len + extra_len)
    data_offset = src.tell()
    if data_offset > archive_size or info.file_size > archive_size - data_offset:
        raise ValueError("Wan VAE ZIP member is outside the checkpoint")
    return data_offset


def _wan_pth_directory(src, namespace, size, digest, half):
    # Verify the pinned file before parsing any pickle metadata.
    _verify_source(src, namespace, size, digest)
    try:
        with zipfile.ZipFile(src, "r") as archive:
            infos = archive.infolist()
            if not 1 <= len(infos) <= 4096:
                raise ValueError("unsupported Wan VAE ZIP member count")
            pickles = [item for item in infos if item.filename.endswith("/data.pkl") or item.filename == "data.pkl"]
            if len(pickles) != 1:
                raise ValueError("Wan VAE checkpoint must contain one data.pkl")
            pickle_info = pickles[0]
            if pickle_info.compress_type != zipfile.ZIP_STORED or not 0 < pickle_info.file_size <= MAX_PTH_METADATA:
                raise ValueError("unsupported Wan VAE metadata record")
            # All records must share a canonical archive root.
            root = pickle_info.filename[:-len("data.pkl")]
            if any(part in ("", ".", "..") for part in pickle_info.filename.split("/")):
                raise ValueError("invalid Wan VAE ZIP path")
            try:
                metadata = archive.read(pickle_info)
                state = _RestrictedWanUnpickler(io.BytesIO(metadata)).load()
            except (pickle.UnpicklingError, EOFError, ValueError, TypeError) as exc:
                raise ValueError(f"unsupported Wan VAE state dictionary: {exc}") from exc
            if not isinstance(state, dict) or not state:
                raise ValueError("Wan VAE state dictionary is empty or unsupported")
            by_name = {item.filename: item for item in infos}
            byteorder = by_name.get(root + "byteorder")
            if byteorder is None or archive.read(byteorder) != b"little":
                raise ValueError("Wan VAE checkpoint must use little-endian storage")
            data_offsets = {}
            tensors = []
            for key, tensor in state.items():
                if not isinstance(key, str) or not isinstance(tensor, _Tensor):
                    raise ValueError("unsupported record in Wan VAE state dictionary")
                if tensor.storage.dtype != "F32":
                    raise ValueError(f"vae.{key}: expected F32 source tensor")
                dims = tensor.shape
                if (not 1 <= len(dims) <= 6 or any(d <= 0 or d > 0xFFFFFFFF for d in dims)
                        or len(tensor.stride) != len(dims) or tensor.offset < 0):
                    raise ValueError(f"vae.{key}: invalid tensor shape or offset")
                expected_stride = 1
                for d, stride in reversed(list(zip(dims, tensor.stride))):
                    if stride != expected_stride:
                        raise ValueError(f"vae.{key}: non-contiguous tensor is unsupported")
                    expected_stride *= d
                elements = math.prod(dims)
                storage = tensor.storage
                if elements > storage.elements or tensor.offset > storage.elements - elements:
                    raise ValueError(f"vae.{key}: tensor view exceeds its storage")
                info = by_name.get(root + "data/" + storage.key)
                if info is None or info.file_size != storage.elements * 4:
                    raise ValueError(f"vae.{key}: missing or incompatible storage record")
                if info.filename not in data_offsets:
                    data_offsets[info.filename] = _zip_member_data_offset(src, info, size)
                row, narrow = _entry(namespace, key, dims, half)
                tensors.append((row, src, data_offsets[info.filename] + tensor.offset * 4,
                                elements * 4, narrow))
    except (zipfile.BadZipFile, OSError, UnicodeDecodeError, struct.error) as exc:
        raise ValueError(f"invalid Wan VAE checkpoint: {exc}") from exc
    yield from tensors


def package_spec(variant):
    try:
        files = FILES_BY_VARIANT[variant]
    except KeyError as exc:
        raise ValueError("FlashHead variant must be lite or pro") from exc
    if variant == "lite":
        return files, b"FH01", LITE_COUNT, LITE_SCHEMA
    return files, b"FH02", PRO_COUNT, PRO_SCHEMA


def package_source_url(variant, namespace, relative):
    package_spec(variant)
    if namespace == "wav":
        repo, revision = WAV2VEC_REPO, WAV2VEC_REVISION
    else:
        repo, revision = FLASHHEAD_REPO, FLASHHEAD_REVISION
    remote_path = relative.split("/", 1)[1]
    return f"https://huggingface.co/{repo}/resolve/{revision}/{remote_path}?download=true"


def package_size_estimate(variant, half):
    """Conservative reservation for one output beside the pinned source files."""
    files, _tag, _count, _schema = package_spec(variant)
    if variant == "lite":
        return 4_083_473_216 if half else 8_161_974_336
    raw = sum(row[1] for row in files.values())
    return int(raw * (0.60 if half else 1.0))


def pack(root, dest, half, variant="lite"):
    from contextlib import ExitStack
    files, tag, expected_count, expected_schema = package_spec(variant)
    if dest.suffix.lower() != ".vklm":
        raise ValueError("output filename must end in .vklm")
    with ExitStack() as stack:
        tensors = []
        for namespace, (path, size, digest, kind) in files.items():
            src = stack.enter_context((root / path).open("rb"))
            if kind == "safetensors":
                tensors.extend(_safetensors_directory(src, namespace, size, digest, half))
            elif kind == "wan-pth":
                tensors.extend(_wan_pth_directory(src, namespace, size, digest, half))
            else:
                raise ValueError(f"unsupported pinned source format {kind}")
        tensors.sort(key=lambda item: item[0])
        fingerprint = 14695981039346656037
        for row, *_ in tensors:
            for b in row[:124]:
                fingerprint = ((fingerprint ^ b) * 1099511628211) & ((1 << 64) - 1)
        if fingerprint != expected_schema or len(tensors) != expected_count:
            raise ValueError(f"unexpected FlashHead {variant.title()} tensor layout")
        with tempfile.NamedTemporaryFile(dir=dest.parent, prefix=".vkfh-", delete=False) as dst:
            tmp = Path(dst.name)
        try:
            with tmp.open("wb") as dst:
                total = HEADER.size + len(tensors) * ENTRY.size
                for _, _, _, n, narrow in tensors:
                    total += ((n // (2 if narrow else 1)) + 63) & ~63
                dst.write(HEADER.pack(b"VKLLM001", 5, tag, len(tensors), bool(half), total, expected_schema))
                for row, *_ in tensors:
                    dst.write(row)
                for _, src, offset, n, narrow in tensors:
                    src.seek(offset)
                    while n:
                        count = min(n, BLOCK)
                        data = src.read(count)
                        if len(data) != count:
                            raise ValueError("short checkpoint tensor read")
                        n -= count
                        if narrow:
                            with np.errstate(over="raise", invalid="raise"):
                                data = np.frombuffer(data, dtype="<f4").astype("<f2").tobytes()
                        dst.write(data)
                    dst.write(bytes(-dst.tell() % 64))
                if dst.tell() != total:
                    raise ValueError("unexpected package length")
                dst.flush()
                os.fsync(dst.fileno())
            os.replace(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)
    print(f"Wrote {dest} ({total:,} bytes, {len(tensors)} tensors, {variant})")


def convert(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--flashhead-dir", required=True, type=Path)
    parser.add_argument("--fh-variant", choices=("lite", "pro"), default="lite",
                        help="checkpoint family; default: lite")
    parser.add_argument("--fh-f16", action="store_true", help="narrow rank 2+ weights to half precision")
    parser.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    try:
        pack(args.flashhead_dir, args.out, args.fh_f16, args.fh_variant)
    except (ValueError, OSError, FloatingPointError, EOFError, pickle.PickleError) as exc:
        parser.error(str(exc))
