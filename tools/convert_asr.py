"""Pack the pinned Georgian FastConformer archive for native vkllm inference."""

import argparse
import hashlib
import io
import math
import os
from pathlib import Path
import pickle
import shutil
import sys
import tarfile
import tempfile
import zipfile

from flashhead import BLOCK, ENTRY, HEADER, _RestrictedWanUnpickler, _Tensor
from flashhead import _zip_member_data_offset


SOURCE_SIZE = 459304960
# Pinned NeMo archive digest -> native identity and embedded checkpoint size.
SOURCE_PINS = {
    # lukab/ka-fastconformer at d2fecea799013991d77b8cbefe9140f6a8807f52
    "88bd7f6cf5b7b20d55ce3232a070a7e58526f39ef5e0460286b9a747d403c226": (b"AS01", 458899567),
    # nvidia/stt_ka_fastconformer_hybrid_large_pc at bdfd7871e0574001e650e741d6201d40205db6bb
    "462fb9a0bafabc3cd1cb73c3c551ace290025bbef20eecb1a564607d22bc133a": (b"AS02", 458899094),
}
TOKENIZER = "88b05fbf9665478987f1078b32f7eed0_tokenizer.model"
CHECKPOINT = "model_weights.ckpt"
VOCAB = 1024
TOKEN_BYTES = 64
COUNT = 689
SCHEMA = 0x05AAB59C2AA3217AE


class _CheckpointReader(_RestrictedWanUnpickler):
    """Use the existing PyTorch state-dict record decoder for this pinned file."""

    _storage_types = dict(_RestrictedWanUnpickler._storage_types, LongStorage="I64")


def _unpack(source, checkpoint):
    if os.fstat(source.fileno()).st_size != SOURCE_SIZE:
        raise ValueError("unexpected Georgian FastConformer archive size")
    pin = SOURCE_PINS.get(hashlib.file_digest(source, "sha256").hexdigest())
    if pin is None:
        raise ValueError("unsupported Georgian FastConformer archive SHA-256")
    tag, checkpoint_size = pin
    source.seek(0)
    tokenizer = None
    seen_checkpoint = False
    with tarfile.open(fileobj=source, mode="r|") as archive:
        for member in archive:
            name = member.name.removeprefix("./")
            if name == TOKENIZER and member.isfile() and member.size == 265314:
                tokenizer = archive.extractfile(member).read()
            elif name == CHECKPOINT and member.isfile() and member.size == checkpoint_size:
                with archive.extractfile(member) as content:
                    shutil.copyfileobj(content, checkpoint, BLOCK)
                seen_checkpoint = True
    if tokenizer is None or not seen_checkpoint or checkpoint.tell() != checkpoint_size:
        raise ValueError("pinned archive has an unexpected tokenizer or weight member")
    checkpoint.seek(0)
    return tokenizer, tag, checkpoint_size


def _metadata(checkpoint, checkpoint_size):
    with zipfile.ZipFile(checkpoint) as archive:
        infos = archive.infolist()
        if not 1 <= len(infos) <= 4096:
            raise ValueError("unsupported ASR checkpoint record count")
        members = {info.filename: info for info in infos}
        if len(members) != len(infos):
            raise ValueError("ASR checkpoint contains duplicate ZIP names")
        root = "model_weights/"
        byteorder = members[root + "byteorder"]
        if byteorder.file_size != 6 or archive.read(byteorder) != b"little":
            raise ValueError("ASR checkpoint must use little-endian storage")
        data = members[root + "data.pkl"]
        if not 0 < data.file_size <= 1 << 20:
            raise ValueError("unsupported ASR checkpoint metadata length")
        state = _CheckpointReader(io.BytesIO(archive.read(data))).load()
        if not isinstance(state, dict):
            raise ValueError("expected an ASR checkpoint state dictionary")
        tensors = {}
        for key, tensor in state.items():
            if not isinstance(key, str) or not isinstance(tensor, _Tensor):
                raise ValueError("unsupported ASR checkpoint tensor record")
            if key.startswith("ctc_decoder."):
                continue
            if tensor.storage.dtype == "I64" and key.endswith(".batch_norm.num_batches_tracked"):
                continue
            shape = tensor.shape
            if (tensor.storage.dtype != "F32" or not 1 <= len(shape) <= 6
                    or any(not 0 < dim <= 0xFFFFFFFF for dim in shape)
                    or len(tensor.stride) != len(shape)):
                raise ValueError(f"unsupported ASR checkpoint tensor {key}")
            stride = 1
            for dim, actual in reversed(list(zip(shape, tensor.stride))):
                if actual != stride:
                    raise ValueError(f"ASR tensor is not contiguous {key}")
                stride *= dim
            storage = tensor.storage
            if not 0 <= tensor.offset <= storage.elements - stride:
                raise ValueError(f"ASR tensor is outside its storage {key}")
            info = members[root + "data/" + storage.key]
            if info.file_size != storage.elements * 4:
                raise ValueError(f"ASR tensor storage size disagrees with metadata {key}")
            offset = _zip_member_data_offset(checkpoint, info, checkpoint_size) + tensor.offset * 4
            tensors[key] = (shape, offset, math.prod(shape) * 4)
    return tensors


def sentencepiece_table(data, vocab, width, *, empty_unknown=False):
    import numpy as np
    import sentencepiece as spm

    tokenizer = spm.SentencePieceProcessor(model_proto=data)
    if tokenizer.get_piece_size() != vocab:
        raise ValueError("unexpected SentencePiece vocabulary size")
    tokens = np.zeros((vocab, width), dtype="<f4")
    for token in range(vocab):
        if tokenizer.is_byte(token):
            raise ValueError("SentencePiece byte fallback is unsupported")
        if tokenizer.is_control(token):
            piece = ""
        elif tokenizer.is_unknown(token):
            piece = "" if empty_unknown else tokenizer.decode([token])
        else:
            piece = tokenizer.id_to_piece(token).replace("\u2581", " ")
        encoded = piece.encode("utf-8")
        if len(encoded) >= width or any(byte < 32 or byte == 127 for byte in encoded):
            raise ValueError(f"unsupported SentencePiece token {token}")
        tokens[token, :len(encoded)] = list(encoded)
    return tokens.tobytes()


def _packed_entry(name, shape):
    encoded = name.encode("ascii")
    if not 0 < len(encoded) < 96:
        raise ValueError(f"unsupported ASR tensor name {name}")
    return ENTRY.pack(encoded, len(shape), *shape, *([0] * (6 - len(shape))), 0)


def _write(checkpoint, dest, tensors, tokens, tag):
    tables = sorted([*tensors, "tokenizer.utf8"])
    entries = []
    size = HEADER.size + len(tables) * ENTRY.size
    schema = 14695981039346656037
    for name in tables:
        shape, offset, count = tensors[name] if name in tensors else ((VOCAB, TOKEN_BYTES), None, len(tokens))
        entry = _packed_entry(name, shape)
        entries.append((entry, offset, count))
        size += (count + 63) & ~63
        for byte in entry[:124]:
            schema = ((schema ^ byte) * 1099511628211) & ((1 << 64) - 1)
    if len(tables) != COUNT or schema != SCHEMA:
        raise ValueError("checkpoint tensors do not match the Georgian FastConformer schema")

    pending = tempfile.NamedTemporaryFile(dir=dest.parent, prefix=dest.name + ".", suffix=".part", delete=False)
    try:
        with pending as output:
            output.write(HEADER.pack(b"VKLLM001", 5, tag, len(tables), 0, size, schema))
            for entry, _, _ in entries:
                output.write(entry)
            for _, offset, count in entries:
                if offset is None:
                    output.write(tokens)
                else:
                    checkpoint.seek(offset)
                    remainder = count
                    while remainder:
                        data = checkpoint.read(min(BLOCK, remainder))
                        if not data:
                            raise ValueError("ASR checkpoint ended in tensor payload")
                        output.write(data)
                        remainder -= len(data)
                output.write(bytes((-count) % 64))
            if output.tell() != size:
                raise ValueError("incorrect ASR package length")
            output.flush()
            os.fsync(output.fileno())
        os.replace(pending.name, dest)
    finally:
        Path(pending.name).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="pinned Georgian FastConformer .nemo archive")
    parser.add_argument("-o", "--output", type=Path, required=True, help="destination .vklm package")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".vklm" or args.checkpoint.resolve() == args.output.resolve():
        parser.error("choose a separate .vklm destination")
    try:
        with args.checkpoint.open("rb") as src, tempfile.TemporaryFile(dir=args.output.parent) as ckpt:
            tokenizer, tag, size = _unpack(src, ckpt)
            _write(ckpt, args.output, _metadata(ckpt, size),
                   sentencepiece_table(tokenizer, VOCAB, TOKEN_BYTES), tag)
    except (OSError, EOFError, KeyError, TypeError, ValueError, ImportError,
            pickle.UnpicklingError, tarfile.TarError, zipfile.BadZipFile) as exc:
        print(f"ASR conversion failed. {exc}", file=sys.stderr)
        return 1
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
