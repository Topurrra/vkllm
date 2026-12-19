"""Offline, pinned GigaAM / OmniVoice conversion to native v5 speech packages."""
import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import re
import struct
import tempfile
from typing import BinaryIO

import numpy as np

from convert import tokenizer_blob
from convert_asr import sentencepiece_table, _packed_entry
from flashhead import HEADER, ENTRY
from inspect_gigaam import inspect as inspect_gigaam, verify_file
from inspect_omnivoice import inspect as inspect_omnivoice
from speech_metadata import read_safetensors_header

# Shared with src/speech_graph.c. These cover the full canonical directory
# and all storage tags. Source-file hashes also cover the weight payloads.
PACKAGES = {
    b"GA01": (639, 0x8382437C175DAD83, "ab0bbc275117f3a7a5fe9da9b497e589bfefef079d1db2e7b0e9ca36c41604b4"),
    b"OV01": (449, 0x2CBB403BC2888ABE, "5a6d8c525f80308d4af9fb3a05f5badf776be0e9d81282b419174742fef804ed"),
}
VOICE_FILES = {
    "config.json": "b7818a1a451ea85c2bc10eb537ef1adcfe8c805994b9c1701c461e12fab92255",
    "tokenizer.json": "408f669b7e2b045fdf54201d815bd364e6667dbd845115da81239c40bc6dcfd1",
    "tokenizer_config.json": "4ab62b5247f77af50613e49bd6df5e105365b827280e0fd8e265ab928b5cbe6f",
    "model.safetensors": "3d72851245a1114380737159714924930740dc40790fd02fc89ff7102d768d89",
}
CODEC_FILES = {
    "config.json": "eefb20806f7104e77c9a5277c9df0f9bb8826b08eb1d4e8ab2b9829b6ef9fac1",
    "preprocessor_config.json": "ae61eea88558608ee2fa86d2aec9fce8d99a5ff75d09cb7651ccce21ae1d9084",
    "model.safetensors": "fe7c5e8785e0a05833e1bfc3e002ec7f55af21e306b2e7154a448c1f54ccfb0d",
}
BPE_SHA = "2227f1f5b7678319bea9f0c2a9364c67099b650029e0fb6482349e6c6169b916"


@dataclass
class Tensor:
    shape: tuple
    source: BinaryIO | bytes
    offset: int = 0
    dtype: str = "<f4"
    transpose: bool = False

    def write(self, output):
        before = output.tell()
        if isinstance(self.source, bytes):
            output.write(self.source)
        else:
            self.source.seek(self.offset)
            remaining = math.prod(self.shape)
            width = np.dtype(self.dtype).itemsize
            while remaining:
                # Largest repacking operation is 1024 x 512 x 16. All other
                # matrices, including text embeddings, stream in bounded blocks.
                n = remaining if self.transpose else min(remaining, 1 << 20)
                if n > 8 << 20:
                    raise ValueError("unexpected transposed convolution size")
                raw = self.source.read(n * width)
                if len(raw) != n * width:
                    raise ValueError("short Safetensors read")
                data = np.frombuffer(raw, dtype=self.dtype).astype("<f4", copy=False)
                if not np.isfinite(data).all():
                    raise ValueError("nonfinite speech weight")
                if self.transpose:
                    data = data.reshape(self.shape[::-1]).transpose(2, 1, 0)
                output.write(data.tobytes(order="C"))
                remaining -= n
        count = output.tell() - before
        if count != math.prod(self.shape) * 4:
            raise ValueError("incorrect F32 payload size")
        output.write(bytes((-count) % 64))


def tensors(stack, path, component):
    directory = read_safetensors_header(path)
    stream = stack.enter_context(path.open("rb"))
    start = 8 + int.from_bytes(stream.read(8), "little")
    result = {}
    for name, meta in directory.items():
        shape = tuple(meta["shape"]) or (1,)
        offset = start + meta["data_offsets"][0]
        transpose = False
        if component == "gigaam" and name.startswith("model.heads.raw."):
            continue  # AI-Guide uses only the formatted transducer
        if component == "voice" and name == "codebook_layer_offsets":
            stream.seek(offset)
            if stream.read(64) != struct.pack("<8q", *(1025 * k for k in range(8))):
                raise ValueError("unsupported audio codebook offsets")
            continue
        if component == "codec":
            if not (name.startswith(("acoustic_decoder.", "fc2.")) or re.fullmatch(
                    r"quantizer\.quantizers\.[0-7]\.(codebook\.embed|project_out\.(weight|bias))", name)):
                continue
            if re.fullmatch(r"acoustic_decoder\.block\.[0-4]\.conv_t1\.weight", name):
                shape = shape[::-1]  # Torch [in,out,k] to native [k,out,in]
                transpose = True
            name = "codec." + name
        dtype = {"F32": "<f4", "F16": "<f2"}.get(meta["dtype"])
        if not dtype:
            raise ValueError(f"unsupported dtype for {name}")
        result[name] = Tensor(shape, stream, offset, dtype, transpose)
    return result


def prepare(stack, family, folder, codec):
    if family == "gigaam":
        if codec is not None:
            raise ValueError("--codec applies only to OmniVoice")
        inspect_gigaam(folder, True)
        records = tensors(stack, folder / "model.safetensors", "gigaam")
        pieces = sentencepiece_table((folder / "e2e_tokenizer.model").read_bytes(), 4026, 128,
                                     empty_unknown=True)
        records["tokenizer.utf8"] = Tensor((4026, 128), pieces)
        return b"GA01", records

    codec = codec or folder / "audio_tokenizer"
    inspect_omnivoice(folder, codec)
    for directory, pins in ((folder, VOICE_FILES), (codec, CODEC_FILES)):
        for name, digest in pins.items():
            verify_file(directory / name, digest)
    records = tensors(stack, folder / "model.safetensors", "voice")
    records.update(tensors(stack, codec / "model.safetensors", "codec"))
    blob = tokenizer_blob(folder / "tokenizer.json")
    if hashlib.sha256(blob).hexdigest() != BPE_SHA:
        raise ValueError("unexpected OmniVoice tokenizer encoding")
    table = np.frombuffer(blob, dtype=np.uint8).astype("<f4").tobytes()
    records["tokenizer.bpe"] = Tensor((len(blob),), table)
    return b"OV01", records


def write_package(dest, tag, records):
    expected_count, expected_schema, expected_sha = PACKAGES[tag]
    rows = []
    size = HEADER.size + len(records) * ENTRY.size
    schema = 14695981039346656037
    for name, tensor in sorted(records.items()):
        entry = _packed_entry(name, tensor.shape)
        rows.append((entry, tensor))
        size += (4 * math.prod(tensor.shape) + 63) & ~63
        for byte in entry[:124]:
            schema = ((schema ^ byte) * 1099511628211) & ((1 << 64) - 1)
    header = HEADER.pack(b"VKLLM001", 5, tag, len(rows), 0, size, schema)
    directory = header + b"".join(e for e, _ in rows)
    if (len(rows) != expected_count or schema != expected_schema
            or hashlib.sha256(directory).hexdigest() != expected_sha):
        raise ValueError("model tensor directory disagrees with the native speech graph")
    pending = tempfile.NamedTemporaryFile(dir=dest.parent, prefix=dest.name + ".", suffix=".part", delete=False)
    try:
        with pending as output:
            output.write(directory)
            for _, tensor in rows:
                tensor.write(output)
            if output.tell() != size:
                raise ValueError("incorrect package size")
            output.flush()
            os.fsync(output.fileno())
        # An existing path must never be overwritten, including a concurrent
        # conversion published between the initial check and this step.
        if os.name == "nt":
            os.rename(pending.name, dest)
        else:
            os.link(pending.name, dest)
    finally:
        Path(pending.name).unlink(missing_ok=True)
    print(f"Wrote {dest} ({size:,} bytes, {len(rows)} tensors, {tag.decode()})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=("gigaam", "omnivoice"))
    parser.add_argument("folder", type=Path, help="pinned local full-context or voice-ka directory")
    parser.add_argument("--codec", type=Path, help="OmniVoice audio_tokenizer directory")
    parser.add_argument("-o", "--output", type=Path, required=True, help="new .vklm file")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".vklm" or args.output.exists():
        parser.error("choose a new .vklm destination")
    try:
        with ExitStack() as stack:
            tag, records = prepare(stack, args.family, args.folder, args.codec)
            write_package(args.output, tag, records)
    except (OSError, ImportError, ValueError, RuntimeError, KeyError, TypeError, RecursionError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
