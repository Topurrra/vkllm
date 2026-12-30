"""Quantize Nemotron-Labs Cascade-3 BF16 into the Lightning GPU pack.

The 52-layer Vulkan path already runs this graph. It only accepts the pinned
NVFP4 / FP8 / BF16 layout. This importer checks the Cascade config, then writes
that layout. Expert and head matrices are absmax NVFP4. Mamba projections are
absmax E4M3. Activation scales are 1 because RMSNorm outputs sit inside the
E4M3 range. KV-cache scales are derived from the K/V rows. This is not NVIDIA's
calibrated NVFP4 recipe.
"""

import io
import json
import math
import struct
from pathlib import Path

import numpy as np


REPO_ID = "nvidia/Nemotron-Labs-Cascade-3-30B-A3B"
REVISION = "382ac0c782af4bf77e1648df08cbfd219b99dcf1"
PATTERN = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
PAYLOAD = 18888937436
COUNT = 18217

_E2M1 = np.array((0., .5, 1., 1.5, 2., 3., 4., 6.), dtype=np.float32)
_E4 = np.array([
    math.ldexp(i, -9) if i < 8 else math.ldexp(8 + i % 8, i // 8 - 10)
    for i in range(127)
], dtype=np.float32)
_F32 = struct.Struct("<f")


def _logical_schema():
    if __package__:
        from .nemotron_lightning import _logical
    else:
        from nemotron_lightning import _logical
    return _logical


def check_schema():
    """Fail if the Lightning physical schema no longer matches the pack."""
    logical = _logical_schema()
    count = 0
    total = 0
    for shard in range(1, 53):
        for name, (mode, shape) in logical(shard).items():
            if name.startswith("mtp."):
                continue
            n = 1
            for dim in shape:
                n *= dim
            if mode == "NVFP4":
                count += 3
                total += n // 2 + n // 16 + 4
            elif mode == "FP8":
                count += 3
                total += n + 8
            elif mode in ("k", "v"):
                count += 2
                total += n * 2 + 4
            elif mode == "BF16":
                count += 1
                total += n * 2
            elif mode == "F32":
                count += 1
                total += n * 4
            else:
                raise ValueError(f"unknown mode {mode} for {name}")
    if count != COUNT or total != PAYLOAD:
        raise ValueError(f"Cascade pack schema drifted: {count} tensors, {total} bytes")
    return count, total


def _require_config(cfg):
    if not isinstance(cfg, dict) or cfg.get("model_type") != "nemotron_h":
        raise ValueError("expected a nemotron_h config.json")
    if cfg.get("quantization_config"):
        raise ValueError("pre-quantized Cascade checkpoints are not this importer")
    pattern = cfg.get("hybrid_override_pattern")
    if pattern != PATTERN:
        raise ValueError(f"refused hybrid pattern {pattern!r}")
    expect = {
        "hidden_size": 2688,
        "num_hidden_layers": 52,
        "vocab_size": 131072,
        "n_routed_experts": 128,
        "num_experts_per_tok": 6,
        "moe_intermediate_size": 1856,
        "moe_shared_expert_intermediate_size": 3712,
        "mamba_num_heads": 64,
        "mamba_head_dim": 64,
        "ssm_state_size": 128,
        "conv_kernel": 4,
        "n_groups": 8,
        "num_attention_heads": 32,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "mlp_hidden_act": "relu2",
        "routed_scaling_factor": 2.5,
    }
    for key, want in expect.items():
        got = cfg.get(key)
        if got != want:
            raise ValueError(f"Cascade config {key}={got!r}, expected {want!r}")


def _to_f32(dtype, raw, count):
    if dtype == "BF16":
        if len(raw) != count * 2:
            raise ValueError("BF16 extent does not match the tensor")
        bits = np.frombuffer(raw, dtype="<u2")
        if np.any((bits & np.uint16(0x7F80)) == np.uint16(0x7F80)):
            raise ValueError("nonfinite BF16")
        wide = bits.astype(np.uint32) << np.uint32(16)
        return wide.view(np.float32)
    if dtype == "F32":
        if len(raw) != count * 4:
            raise ValueError("F32 extent does not match the tensor")
        values = np.frombuffer(raw, dtype="<f4")
        if not np.isfinite(values).all():
            raise ValueError("nonfinite F32")
        return values
    if dtype == "F16":
        if len(raw) != count * 2:
            raise ValueError("F16 extent does not match the tensor")
        return np.frombuffer(raw, dtype="<f2").astype(np.float32)
    raise ValueError(f"unsupported source dtype {dtype}")


def _f32_to_bf16(values):
    bits = values.astype(np.float32, copy=False).view(np.uint32)
    hi = bits >> np.uint32(16)
    low = bits & np.uint32(0xFFFF)
    up = (low > np.uint32(0x8000)) | ((low == np.uint32(0x8000)) & ((hi & np.uint32(1)) != 0))
    hi = (hi + up.astype(np.uint32)).astype(np.uint16)
    if np.any((hi & np.uint16(0x7F80)) == np.uint16(0x7F80)):
        raise ValueError("BF16 rounding produced a nonfinite value")
    return hi.tobytes()


def _fp8_codes(values, scale):
    mag = np.minimum(np.abs(values) / scale, np.float32(448.0))
    # Same midpoint rule as nl_model.c quantize().
    borders = (_E4[:126] + _E4[1:127]) * np.float32(0.5)
    code = np.searchsorted(borders, mag, side="right").astype(np.uint8)
    tie = mag == borders[np.clip(code, 0, 125)]
    odd = (np.clip(code, 0, 125) & 1) != 0
    code = np.where(tie & ~odd & (code > 0), code - 1, code).astype(np.uint8)
    sign = np.signbit(values).astype(np.uint8) << np.uint8(7)
    return (code + sign).astype(np.uint8)


def _quant_fp8(values):
    amax = float(np.max(np.abs(values))) if values.size else 0.0
    scale = np.float32(1.0 if amax == 0.0 else amax / 448.0)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("invalid FP8 scale")
    return _fp8_codes(values, scale).tobytes(), bytes(_F32.pack(float(scale)))


def _quant_nvfp4(values, cols):
    if values.ndim != 1 or cols < 16 or cols % 16 or values.size % cols:
        raise ValueError("NVFP4 matrix must be row-major and a multiple of 16")
    rows = values.size // cols
    matrix = values.reshape(rows, cols)
    amax = float(np.max(np.abs(matrix))) if matrix.size else 0.0
    global_scale = np.float32(1.0 if amax == 0.0 else amax / (6.0 * 448.0))
    if not np.isfinite(global_scale) or global_scale <= 0:
        raise ValueError("invalid NVFP4 global scale")
    blocks = matrix.reshape(rows, cols // 16, 16)
    block_amax = np.max(np.abs(blocks), axis=2)
    target = block_amax / (np.float32(6.0) * global_scale)
    code = np.searchsorted(_E4[1:127], target, side="left")
    code = np.clip(code, 0, 125) + 1
    # Prefer the closer of code and code-1 when both are in range.
    prev = np.clip(code - 1, 1, 126)
    closer = np.abs(_E4[prev] - target) < np.abs(_E4[code] - target)
    code = np.where(closer, prev, code).astype(np.uint8)
    code = np.where(block_amax == 0, np.uint8(1), code)
    decoded = (_E4[code] * global_scale).astype(np.float32)
    if np.any(decoded <= 0) or not np.isfinite(decoded).all():
        raise ValueError("NVFP4 block scale did not stay positive")
    mag = np.abs(blocks) / decoded[:, :, None]
    idx = np.abs(mag[..., None] - _E2M1).argmin(axis=-1).astype(np.uint8)
    sign = np.signbit(blocks).astype(np.uint8) << np.uint8(3)
    nibbles = idx | sign
    packed = nibbles[:, :, 0::2] | (nibbles[:, :, 1::2] << np.uint8(4))
    return packed.reshape(-1).tobytes(), code.reshape(-1).tobytes(), bytes(_F32.pack(float(global_scale)))


def _kv_scale(values, cols):
    """A cache scale that keeps a unit-RMS activation inside E4M3."""
    matrix = values.reshape(-1, cols)
    # std(y) ~= ||row||_2 for a unit-RMS RMSNorm input (NOT divided by sqrt(cols)).
    row = np.sqrt(np.sum(matrix * matrix, axis=1))
    bound = float(np.max(row)) * 12.0
    scale = np.float32(1.0 if bound <= 0 else max(bound / 448.0, 1e-6))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("invalid KV scale")
    return bytes(_F32.pack(float(scale)))


class _Shards:
    def __init__(self, directory, weight_map, download, repo):
        self.directory = directory
        self.weight_map = weight_map
        self.download = download
        self.repo = repo
        self.open = {}

    def _path(self, filename):
        path = self.directory / filename
        if self.download and not path.is_file():
            from huggingface_hub import hf_hub_download
            try:
                hf_hub_download(repo_id=self.repo, filename=filename, revision=REVISION,
                                local_dir=self.directory)
            except Exception as exc:
                raise OSError(f"failed to download {filename}: {exc}") from exc
        if not path.is_file():
            raise FileNotFoundError(filename)
        return path

    def read(self, name):
        filename = self.weight_map.get(name)
        if not filename:
            raise ValueError(f"missing Cascade tensor {name}")
        slot = self.open.get(filename)
        if slot is None:
            path = self._path(filename)
            stream = path.open("rb")
            prefix = stream.read(8)
            if len(prefix) != 8:
                raise ValueError(f"short safetensors header in {filename}")
            length = int.from_bytes(prefix, "little")
            header = json.loads(stream.read(length))
            slot = (stream, 8 + length, header)
            self.open[filename] = slot
        stream, base, header = slot
        item = header.get(name)
        if not isinstance(item, dict):
            raise ValueError(f"{name} is not in {filename}")
        dtype = item["dtype"]
        shape = tuple(item["shape"])
        start, stop = item["data_offsets"]
        stream.seek(base + start)
        raw = stream.read(stop - start)
        if len(raw) != stop - start:
            raise ValueError(f"short read of {name}")
        return dtype, shape, raw, stream, base + start

    def close(self):
        for stream, _, _ in self.open.values():
            stream.close()
        self.open.clear()


def _emit(writer, name, dtype, shape, payload):
    writer.tensor(name, dtype, shape, io.BytesIO(payload), 0)


def _emit_copied(writer, name, dtype, shape, stream, offset):
    writer.tensor(name, dtype, shape, stream, offset)


def export_model(directory, writer, *, download=False):
    """Write a Lightning-layout pack. The caller publishes it only after success."""
    check_schema()
    directory = Path(directory)
    if download:
        directory.mkdir(parents=True, exist_ok=True)
        from huggingface_hub import hf_hub_download
        for name in ("config.json", "model.safetensors.index.json", "tokenizer.json"):
            try:
                hf_hub_download(repo_id=REPO_ID, filename=name, revision=REVISION,
                                local_dir=directory)
            except Exception as exc:
                raise OSError(f"failed to download Cascade {name}: {exc}") from exc

    config_path = directory / "config.json"
    index_path = directory / "model.safetensors.index.json"
    tok_path = directory / "tokenizer.json"
    if not config_path.is_file() or not index_path.is_file() or not tok_path.is_file():
        raise FileNotFoundError("Cascade conversion needs config.json, the safetensors index and tokenizer.json")
    _require_config(json.loads(config_path.read_text(encoding="utf-8")))
    weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    if not isinstance(weight_map, dict):
        raise ValueError("invalid safetensors index")

    if __package__:
        from .nl_token import build_tokenizer_compatible
    else:
        from nl_token import build_tokenizer_compatible
    writer.tokenizer(build_tokenizer_compatible(tok_path))

    logical = _logical_schema()
    shards = _Shards(directory, weight_map, download, REPO_ID)
    try:
        for shard in range(1, 53):
            for name, (mode, shape) in logical(shard).items():
                if name.startswith("mtp."):
                    continue
                count = 1
                for dim in shape:
                    count *= dim
                if mode in ("BF16", "F32", "k", "v", "FP8", "NVFP4"):
                    dtype, src_shape, raw, stream, offset = shards.read(name)
                    if math.prod(src_shape) != count:
                        raise ValueError(f"{name} has shape {src_shape}, expected {shape}")
                if mode == "BF16" and dtype == "BF16":
                    _emit_copied(writer, name, "BF16", shape, stream, offset)
                elif mode == "F32" and dtype == "F32":
                    _emit_copied(writer, name, "F32", shape, stream, offset)
                elif mode in ("BF16", "F32"):
                    values = _to_f32(dtype, raw, count)
                    if mode == "BF16":
                        _emit(writer, name, "BF16", shape, _f32_to_bf16(values))
                    else:
                        _emit(writer, name, "F32", shape, values.astype("<f4", copy=False).tobytes())
                elif mode in ("k", "v"):
                    if dtype != "BF16":
                        values = _to_f32(dtype, raw, count)
                        _emit(writer, name, "BF16", shape, _f32_to_bf16(values))
                        scale = _kv_scale(values, shape[-1])
                    else:
                        _emit_copied(writer, name, "BF16", shape, stream, offset)
                        scale = _kv_scale(_to_f32(dtype, raw, count), shape[-1])
                    scale_name = name[:-6] + mode + "_scale"
                    _emit(writer, scale_name, "F32", (1,), scale)
                elif mode == "FP8":
                    codes, weight_scale = _quant_fp8(_to_f32(dtype, raw, count))
                    _emit(writer, name, "F8_E4M3", shape, codes)
                    _emit(writer, name + "_scale", "F32", (), weight_scale)
                    _emit(writer, name[:-6] + "input_scale", "F32", (1,), _F32.pack(1.0))
                elif mode == "NVFP4":
                    packed, blocks, global_scale = _quant_nvfp4(_to_f32(dtype, raw, count), shape[-1])
                    rows = shape[0]
                    _emit(writer, name, "U8", (rows, shape[-1] // 2), packed)
                    _emit(writer, name + "_scale", "F8_E4M3", (rows, shape[-1] // 16), blocks)
                    _emit(writer, name + "_scale_2", "F32", (), global_scale)
                else:
                    raise ValueError(f"unsupported pack mode {mode}")
            print(f"Cascade: packed layer shard {shard}/52", flush=True)
    finally:
        shards.close()
