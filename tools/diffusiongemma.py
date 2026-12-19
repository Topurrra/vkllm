"""Plan and stream the pinned DiffusionGemma BF16 text checkpoint."""

import hashlib
import json
import math
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Iterator, Mapping, Tuple


REPO_ID = "google/diffusiongemma-26B-A4B-it"
REVISION = "cd40195554d3cfcb56f34b9adfb66efc790ed5b6"
Shape = Tuple[int, ...]
_DEC = "model.decoder."
_ENC = "model.encoder.language_model."

_METADATA = {
    "config.json": (3469, "13b11d2fe87302cc2332c64eb9eb4ac305d9b8a123ffe9c5cb5b1920fc70c506"),
    "generation_config.json": (357, "99334f763c3dbe8b161aeaca1c150a05344299fda2d2e4a0e1d342c744461200"),
    "tokenizer_config.json": (2741, "a284d1243b62be31faa9c13e1c28cece940c4abaa7bd9ad87b94f61b40687200"),
    "chat_template.jinja": (18575, "9aeb7eac68ad87bba7567e9d4597ff203e5609f1b427d9e823437d0142cc61bf"),
    "model.safetensors.index.json": (104650, "6e33e8465d55fe6c7bc0a5453c7a4b341e6467d032c6ded82aaf439f61dac69a"),
}

# JSON header length, complete file length and LFS SHA-256 at REVISION, in order.
_SHARDS = (
    (5552, 4732780476, "3efe137998af7d2bde4e3ab04ab3524823699a4ac3130adace5003ef40cceeb6"),
    (8136, 4884578006, "4a39d68c756fb26bbd2a54f2b8d550047ea98f3152f87ec75db825c8e17934a7"),
    (8008, 4913414742, "ac6083e3489215ca032501714b78832e5cc4c945a8dbbb905b5292a4e95bc75e"),
    (8160, 4884578030, "865b66393de5a9c752e67beae1bd2c860c12786b72ad86ca9345c00b7b586e60"),
    (8080, 4913414814, "a87e01bed77ad9d2234851267d99af583ff79c7a86d7494fe08ae0f9de9cd318"),
    (8200, 4884578070, "077e841b3b138fbc38df2c36665abdaafa96b8c96f968e2263a7452afaa912ab"),
    (8080, 4913414814, "13a18b3c04a7f19a16385dd8a0d7fd0b9cc89ef131e4294a063c31c7d90c58ef"),
    (8200, 4884578070, "aca5d3bdfc84700bd55b475781cb46e5608104c4832d2abe111a119ddcb23ff7"),
    (8080, 4913414814, "8e2418867354e5cb356c0af8ccfdcc60bc363500674d6cf395991e7d6219eb29"),
    (8200, 4884578070, "93d564b7dd686464a5c068ff9665cd5d3bca399c2ce320aecd41bd011e3787d5"),
    (59784, 2838371118, "afec047176bb2a05f078566576aec6bdb71ad4d041275d0d0c89473fda6d6d87"),
)


@dataclass(frozen=True)
class TextMetadata:
    hidden_size: int = 2816
    vocab_size: int = 262144
    intermediate_size: int = 2112
    moe_intermediate_size: int = 704
    num_experts: int = 128
    top_k_experts: int = 8
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    num_global_key_value_heads: int = 2
    head_dim: int = 256
    global_head_dim: int = 512
    sliding_window: int = 1024
    max_position_embeddings: int = 262144
    rms_norm_eps: float = 1e-6
    final_logit_softcapping: float = 30.0
    layer_types: Tuple[str, ...] = (("sliding_attention",) * 5 + ("full_attention",)) * 5
    local_theta: float = 10000.0
    global_theta: float = 1000000.0
    partial_rotary_factor: float = 0.25
    pad_token_id: int = 0
    bos_token_id: int = 2
    eos_token_ids: Tuple[int, ...] = (1, 106, 50)
    canvas_length: int = 256
    max_denoising_steps: int = 48
    t_min: float = 0.4
    t_max: float = 0.8
    entropy_bound: float = 0.1
    stability_threshold: int = 1
    confidence_threshold: float = 0.005


@dataclass(frozen=True)
class TensorSpec:
    source: str
    shard: str
    shape: Shape
    aliases: Tuple[str, ...]  # other logical HF names backed by this allocation


@dataclass(frozen=True)
class TextPlan:
    metadata: TextMetadata
    tensors: Tuple[TensorSpec, ...]
    excluded: Tuple[str, ...]


@dataclass(frozen=True)
class Descriptor:
    """Observed safetensors header information, using the on-disk dtype name."""
    shard: str
    shape: Shape
    dtype: str


def _require(actual, expected, path: str) -> None:
    """Check raw JSON types too. In particular True == 1 in Python."""
    if type(actual) is not type(expected):
        raise ValueError(f"{path}: expected {type(expected).__name__}")
    if isinstance(expected, dict):
        for key, value in expected.items():
            if key not in actual:
                raise ValueError(f"{path}: missing {key}")
            _require(actual[key], value, f"{path}.{key}")
        for key in actual:
            if key not in expected:
                raise ValueError(f"{path}: unsupported {key}")
    elif isinstance(expected, (list, tuple)):
        if len(actual) != len(expected):
            raise ValueError(f"{path}: expected {len(expected)} entries")
        for i, value in enumerate(expected):
            _require(actual[i], value, f"{path}[{i}]")
    elif actual != expected:
        raise ValueError(f"{path}: expected {expected!r}")


def parse_metadata(revision: str, config: dict, generation_config: dict) -> TextMetadata:
    """Accept only the original text and sampler configuration, before shard I/O."""
    _require(revision, REVISION, "revision")
    if type(config) is not dict or type(config.get("vision_config")) is not dict:
        raise ValueError("expected the original composite DiffusionGemma config")
    if config["vision_config"].get("model_type") != "gemma4_vision":
        raise ValueError("unexpected vision tower")
    # Vision settings are intentionally opaque. Only the text side is imported.
    m = TextMetadata()
    text = {key: getattr(m, key) for key in (
        "hidden_size", "vocab_size", "intermediate_size", "moe_intermediate_size",
        "num_experts", "top_k_experts", "num_attention_heads", "num_key_value_heads",
        "num_global_key_value_heads", "head_dim", "global_head_dim", "sliding_window",
        "max_position_embeddings", "rms_norm_eps", "final_logit_softcapping",
        "pad_token_id", "bos_token_id",
    )}
    text.update(
        model_type="diffusion_gemma_text", dtype="bfloat16", attention_bias=False,
        attention_dropout=0.0, eos_token_id=1, hidden_activation="gelu_pytorch_tanh",
        initializer_range=0.02, num_hidden_layers=len(m.layer_types),
        layer_types=list(m.layer_types), tie_word_embeddings=True,
        use_bidirectional_attention="vision",
        rope_parameters={
            "sliding_attention": {"rope_type": "default", "rope_theta": m.local_theta},
            "full_attention": {"rope_type": "proportional", "rope_theta": m.global_theta,
                               "partial_rotary_factor": m.partial_rotary_factor},
        },
    )
    _require(config, {
        "architectures": ["DiffusionGemmaForBlockDiffusion"], "model_type": "diffusion_gemma",
        "canvas_length": m.canvas_length, "dtype": "bfloat16", "eos_token_id": [1, 106],
        "boi_token_id": 255999, "eoi_token_id": 258882, "image_token_id": 258880,
        "initializer_range": 0.02, "text_config": text, "tie_word_embeddings": True,
        "transformers_version": "5.8.0.dev0", "vision_soft_tokens_per_image": 280,
        "vision_config": config["vision_config"],
    }, "config")
    _require(generation_config, {
        "confidence_threshold": m.confidence_threshold, "eos_token_id": list(m.eos_token_ids),
        "max_denoising_steps": m.max_denoising_steps, "max_new_tokens": m.canvas_length,
        "pad_token_id": m.pad_token_id, "stability_threshold": m.stability_threshold,
        "t_max": m.t_max, "t_min": m.t_min, "transformers_version": "5.8.0.dev0",
        "sampler_config": {"_cls_name": "EntropyBoundSamplerConfig", "entropy_bound": m.entropy_bound},
    }, "generation_config")
    return m


def _shared_layers(m: TextMetadata) -> Iterator[Tuple[str, Shape]]:
    h, dff = m.hidden_size, m.intermediate_size
    e, f = m.num_experts, m.moe_intermediate_size
    for i, kind in enumerate(m.layer_types):
        prefix = f"layers.{i}."
        local = kind == "sliding_attention"
        d = m.head_dim if local else m.global_head_dim
        q = m.num_attention_heads * d
        kv = (m.num_key_value_heads if local else m.num_global_key_value_heads) * d
        attn = prefix + "self_attn."
        yield attn + "q_proj.weight", (q, h)
        yield attn + "o_proj.weight", (h, q)
        yield attn + "k_proj.weight", (kv, h)
        if local:
            yield attn + "v_proj.weight", (kv, h)
        for name in ("q_norm", "k_norm"):
            yield attn + name + ".weight", (d,)
        for name in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
                     "pre_feedforward_layernorm_2", "post_feedforward_layernorm",
                     "post_feedforward_layernorm_1", "post_feedforward_layernorm_2"):
            yield prefix + name + ".weight", (h,)
        yield prefix + "mlp.gate_proj.weight", (dff, h)
        yield prefix + "mlp.up_proj.weight", (dff, h)
        yield prefix + "mlp.down_proj.weight", (h, dff)
        yield prefix + "router.proj.weight", (e, h)
        yield prefix + "router.scale", (h,)
        yield prefix + "router.per_expert_scale", (e,)
        yield prefix + "experts.gate_up_proj", (e, 2 * f, h)
        yield prefix + "experts.down_proj", (e, h, f)


def _text_layout(m: TextMetadata) -> Iterator[Tuple[str, Shape, Tuple[str, ...]]]:
    h, dff = m.hidden_size, m.intermediate_size
    yield _DEC + "embed_tokens.weight", (m.vocab_size, h), (_ENC + "embed_tokens.weight", "lm_head.weight")
    yield _DEC + "norm.weight", (h,), (_ENC + "norm.weight",)
    sc = _DEC + "self_conditioning."
    yield sc + "pre_norm.weight", (h,), ()
    yield sc + "gate_proj.weight", (dff, h), ()
    yield sc + "up_proj.weight", (dff, h), ()
    yield sc + "down_proj.weight", (h, dff), ()
    for suffix, shape in _shared_layers(m):
        yield _DEC + suffix, shape, (_ENC + suffix,)
    # Buffers are serialized on both sides, even with tied parameters.
    for i in range(len(m.layer_types)):
        for side in (_ENC, _DEC):
            yield side + f"layers.{i}.layer_scalar", (1,), ()


def _vision_names() -> Iterator[str]:
    yield "model.encoder.embed_vision.embedding_projection.weight"
    tower = "model.encoder.vision_tower."
    for leaf in ("patch_embedder.input_proj.weight", "patch_embedder.position_embedding_table",
                 "std_bias", "std_scale"):
        yield tower + leaf
    for i in range(27):
        prefix = tower + f"encoder.layers.{i}."
        for leaf in ("input_layernorm", "post_attention_layernorm", "post_feedforward_layernorm",
                     "pre_feedforward_layernorm", "self_attn.q_norm", "self_attn.k_norm",
                     "self_attn.q_proj.linear", "self_attn.k_proj.linear", "self_attn.v_proj.linear",
                     "self_attn.o_proj.linear", "mlp.down_proj.linear", "mlp.gate_proj.linear",
                     "mlp.up_proj.linear"):
            yield prefix + leaf + ".weight"


def plan_text_import(revision: str, config: dict, generation_config: dict,
                     weight_map: Mapping[str, str]) -> TextPlan:
    """Resolve each required physical source once. Reject serialized tied copies."""
    m = parse_metadata(revision, config, generation_config)
    if not isinstance(weight_map, Mapping):
        raise ValueError("expected index weight_map")
    shards = {f"model-{i:05d}-of-00011.safetensors" for i in range(1, 12)}
    allowed_vision = set(_vision_names())
    physical = []
    logical = set()
    for source, shape, aliases in _text_layout(m):
        if source not in weight_map:
            raise ValueError(f"missing required tensor {source}")
        for name in (source,) + aliases:
            if name in logical or (name != source and name in weight_map):
                raise ValueError(f"conflicting tensor alias {name}")
            logical.add(name)
        physical.append(TensorSpec(source, weight_map[source], shape, aliases))
    excluded = []
    for name, shard in weight_map.items():
        if type(shard) is not str or shard not in shards:
            raise ValueError(f"unexpected shard for {name}")
        if name in allowed_vision:
            excluded.append(name)
        elif name not in logical:
            raise ValueError(f"unsupported tensor {name}")
    return TextPlan(m, tuple(physical), tuple(sorted(excluded)))


def validate_text_tensors(plan: TextPlan, descriptors: Mapping[str, Descriptor]) -> None:
    """Validate observed text headers against a plan before materializing tensors."""
    if not isinstance(descriptors, Mapping):
        raise ValueError("expected tensor descriptors by physical name")
    known = set(plan.excluded)
    for spec in plan.tensors:
        desc = descriptors.get(spec.source)
        if not isinstance(desc, Descriptor):
            raise ValueError(f"unresolved tensor {spec.source}")
        _require(desc.shard, spec.shard, spec.source + ".shard")
        _require(desc.dtype, "BF16", spec.source + ".dtype")
        _require(desc.shape, spec.shape, spec.source + ".shape")
        known.add(spec.source)
    for name in descriptors:
        if name not in known:
            raise ValueError(f"unindexed tensor or duplicate alias {name}")


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate DiffusionGemma key {key}")
        obj[key] = value
    return obj


def _read(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("truncated DiffusionGemma file")
    return data


def _header(stream, filename, header_size, size, assignments, descriptors):
    """Preflight a pinned shard and leave the handle at the first payload byte."""
    if stream.seek(0, 2) != size:
        raise ValueError(f"wrong file length for {filename}")
    stream.seek(0)
    prefix = _read(stream, 8)
    if int.from_bytes(prefix, "little") != header_size:
        raise ValueError(f"wrong header length for {filename}")
    header = _read(stream, header_size)
    try:
        entries = json.loads(header.decode("utf-8"), object_pairs_hook=_unique)
    except RecursionError as exc:
        raise ValueError(f"nested header in {filename}") from exc
    if type(entries) is not dict or entries.pop("__metadata__", None) != {"format": "pt"}:
        raise ValueError(f"unexpected metadata in {filename}")

    spans = []
    base = 8 + header_size
    for name, item in entries.items():
        if assignments.pop(name, None) != filename:
            raise ValueError(f"duplicate, misplaced or unindexed tensor {name}")
        if type(item) is not dict or item.keys() != {"shape", "dtype", "data_offsets"}:
            raise ValueError(f"malformed tensor {name}")
        shape, offsets = item["shape"], item["data_offsets"]
        if (item["dtype"] != "BF16" or type(shape) is not list or not 1 <= len(shape) <= 3
                or any(type(d) is not int or not 0 < d < 2**32 for d in shape)
                or type(offsets) is not list or len(offsets) != 2
                or any(type(n) is not int or not 0 <= n <= size - base for n in offsets)
                or offsets[1] - offsets[0] != 2 * math.prod(shape)):
            raise ValueError(f"invalid BF16 descriptor for {name}")
        descriptors[name] = Descriptor(filename, tuple(shape), item["dtype"])
        spans.append((base + offsets[0], base + offsets[1], name))
    spans.sort()
    end = base
    for start, stop, name in spans:
        if start != end:
            raise ValueError(f"gap or overlap before {name}")
        end = stop
    if end != size:
        raise ValueError(f"incomplete payload in {filename}")
    return hashlib.sha256(prefix + header), spans


_CHUNK = 4 << 20


class _BF16Reader:
    """Hash exactly the data copied by the synchronous text package writer."""

    def __init__(self, stream, digest, name, end):
        self.stream, self.digest = stream, digest
        self.name, self.end = name, end

    def seek(self, offset):
        if self.stream.tell() != offset:
            raise ValueError(f"nonsequential copy of {self.name}")
        return offset

    def read(self, size):
        import numpy as np

        if not 0 < size <= _CHUNK or size % 2 or self.stream.tell() + size > self.end:
            raise ValueError(f"invalid BF16 read for {self.name}")
        data = _read(self.stream, size)
        self.digest.update(data)
        if ((np.frombuffer(data, dtype="<u2") & 0x7f80) == 0x7f80).any():
            raise ValueError(f"nonfinite BF16 in {self.name}")
        return data


def export_model(directory, writer, *, download=False):
    """Stream the text subset into a staging writer. Publish only on success."""
    if __package__:
        from .dg_token import build_tokenizer
    else:
        from dg_token import build_tokenizer

    def source(name):
        if download:
            from huggingface_hub import hf_hub_download
            try:
                hf_hub_download(repo_id=REPO_ID, filename=name, revision=REVISION,
                                local_dir=directory)
            except Exception as exc:
                raise OSError(f"failed to download DiffusionGemma {name}: {exc}") from exc
        return directory / name

    def metadata(name):
        size, digest = _METADATA[name]
        with source(name).open("rb") as stream:
            data = stream.read(size + 1)
        if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"expected pinned DiffusionGemma {name} at {REVISION}")
        if name.endswith(".json"):
            return json.loads(data, object_pairs_hook=_unique)

    assignments = metadata("model.safetensors.index.json")["weight_map"]
    plan = plan_text_import(REVISION, metadata("config.json"), metadata("generation_config.json"),
                            assignments)
    metadata("tokenizer_config.json")
    metadata("chat_template.jinja")
    # The tokenizer compiler checks the pinned tokenizer.json before parsing.
    writer.tokenizer(build_tokenizer(source("tokenizer.json")))

    # Admit the entire inventory before streaming any weights. Keep the checked
    # handles open so that replacing a file cannot switch its payload underneath us.
    descriptors = {}
    excluded = set(plan.excluded)
    with ExitStack() as stack:
        shards = []
        for i, (header_size, size, expected) in enumerate(_SHARDS, 1):
            filename = f"model-{i:05d}-of-00011.safetensors"
            stream = stack.enter_context(source(filename).open("rb"))
            digest, spans = _header(stream, filename, header_size, size, assignments, descriptors)
            shards.append((filename, stream, expected, digest, spans))
        if assignments:
            raise ValueError("incomplete DiffusionGemma index coverage")
        validate_text_tensors(plan, descriptors)

        for filename, stream, expected, digest, spans in shards:
            for start, end, name in spans:
                if name in excluded:
                    # Vision must match the pinned source but has no package entry.
                    while stream.tell() < end:
                        digest.update(_read(stream, min(_CHUNK, end - stream.tell())))
                    continue
                desc = descriptors[name]
                reader = _BF16Reader(stream, digest, name, end)
                writer.tensor(name, desc.dtype, desc.shape, reader, start)
                if stream.tell() != end:
                    raise ValueError(f"incomplete copy of {name}")
            if stream.read(1) or digest.hexdigest() != expected:
                raise ValueError(f"expected pinned DiffusionGemma SHA-256 for {filename}")
