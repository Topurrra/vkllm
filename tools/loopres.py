"""Required layer-visit metadata for the opt-in LR01 raw CPU reader."""
import hashlib
import json
import os
from pathlib import Path
import struct

if __package__:
    from .checkpoint_io import verify_file, checked_tensors
else:
    from checkpoint_io import verify_file, checked_tensors

REPO = "sabicap/sabi-noema-1.5"
REVISION = "5124b31c9d04218c82623a0bd963a4db5e16ef99"
# Pinned Hub LFS SHA-256 (the Xet transport ETag is a different identifier).
FILES = {
    "chat_template.jinja": (8952, "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041"),
    "loopres_adapter/adapter.safetensors": (24059400, "f13eb906d4e923cb829a90147ec4a7a1461331e7da51d958abbc19664f4de119"),
    "model-00001-of-00012.safetensors": (4997475144, "924b6ecd173f7bb941df0e74b06d80b310d33c3cfb5f3d80bdb7d50d3dd6870f"),
    "model-00002-of-00012.safetensors": (4965146368, "7d050e44e2854cf839db67fcda02cf6a220687aa6dbe2afd146cb89e01c508b9"),
    "model-00003-of-00012.safetensors": (4996707368, "7b19318f506fd1d01ab5c34616acc39c12647a1d2fee0d29d876a035ea0e5b8b"),
    "model-00004-of-00012.safetensors": (4902313688, "7ba90791ad69f639a779e4e1793542d937f17c01efae161cc5963c8dc88453b3"),
    "model-00005-of-00012.safetensors": (4974752704, "da3fff14b4785d2827ef4be2079c83b883d2e0722834bf4964bf65b718d2865f"),
    "model-00006-of-00012.safetensors": (4924268384, "e17a480bbbcc4c91274a1786ef9425316feaa7bd47f4a7d2b7736b41ba4d0de3"),
    "model-00007-of-00012.safetensors": (4974752704, "0643ab1c0f320f3df82af56118ca296b066d61fc79851e987566a3c4d0d7d9d4"),
    "model-00008-of-00012.safetensors": (4902231744, "8fc503ac7dd9bd2d0d0aa25ffb08e6250f5b257fcc9addf9abbc4fddf6b300fd"),
    "model-00009-of-00012.safetensors": (4996789336, "e6b131909c668725f0ac097a0cafd595c2ac940a0afcef15e62bddc5943e64f3"),
    "model-00010-of-00012.safetensors": (4902231760, "11664075c65b7b5aa82b858e2bec4cb1fbff384b85aa08ba97b6e765cd9560e6"),
    "model-00011-of-00012.safetensors": (2634156168, "2e24c6adeec1ea684d1626452f663886cb7a3654dc5a183b29b32bb2c513b3d6"),
    "model-00012-of-00012.safetensors": (2542796928, "679703f5ea663158ac8d77bd05953ea34c22958ed7f9fa18c60225865876066e"),
    "tokenizer.json": (19989325, "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523"),
}
# Canonical JSON (allow whitespace differences in local snapshots).
CONFIG = "7a8f343cfa047ae9e264ad58c06f88c5d99cc6ebad3a8d1a59923a0458b1045d"
ADAPTER_CONFIG = "b8f9655aa3f2f2530d7a3dcee7ee1eef2ff19ef810599c830c3f9dc6d1af5c6d"


def canonical(obj):
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, allow_nan=False).encode("utf-8")


def checked_config(path, digest):
    with open(path, "rb") as f:
        raw = f.read(65537)
    if len(raw) > 65536:
        raise ValueError(f"{path}: oversized graph config")
    cfg = json.loads(raw)
    if not isinstance(cfg, dict) or hashlib.sha256(canonical(cfg)).hexdigest() != digest:
        raise ValueError(f"{path}: unsupported graph config or revision")
    return cfg


def visit_plan(layers, start, end, passes, group, exit_mix):
    """Compact half-open spans. State slot = span offset + layer - first layer."""
    if not (0 <= start < end <= layers <= 256 and 2 <= passes <= 8 and
            0 < group <= end - start and (end - start) % group == 0):
        raise ValueError("invalid repeated-layer schedule")
    spans, sites = [], []
    visits = 0
    for first, last, index in ([(0, start, 0)] +
                               [(start, end, p) for p in range(passes)] +
                               [(end, layers, 0)]):
        if first == last:
            continue
        spans.append(dict(first=first, end=last, pass_index=index, state_offset=visits))
        if index:
            sites.extend(range(visits, visits + last - first, group))
        visits += last - first
    if exit_mix:
        sites.append(start + passes * (end - start))
    return dict(layers=layers, spans=spans, visits=visits, mix_before_visit=sites,
                state="independent-per-visit", position="once-per-token")


def router_shapes():
    shapes = {"loopres.A_q.%d" % i: [128, 5120] for i in range(9)}
    shapes.update({"loopres.B_q.%d" % i: [5120, 128] for i in range(9)})
    shapes.update({"loopres.k_loop": [25, 5120], "loopres.norm_key.weight": [5120],
                   "loopres.norm_query.weight": [5120], "loopres.rel_bias": [9, 8, 25],
                   "loopres.w_pseudo": [2, 9, 5120]})
    return shapes


def encode_header(header, metadata):
    # Preserve common fields from n_tensors onward, including absolute offsets.
    # No valid classic header is ever written at offset zero.
    if header[:8] != b"VKLLM001":
        raise ValueError("required graph metadata needs the native model writer")
    body = canonical(metadata)
    return struct.pack("<8sI4s", header[:8], 6, b"LR01") + header[12:] + struct.pack("<I", len(body)) + body


def graph_record(adapter, layers):
    if (layers != 64 or not isinstance(adapter, dict)
            or hashlib.sha256(canonical(adapter)).hexdigest() != ADAPTER_CONFIG):
        raise ValueError("unrecognized LR01 binding")
    schedule = visit_plan(layers, adapter["loop_start"], adapter["loop_end"],
                          adapter["num_loops"], 4, adapter["loopres_exit_attn"])
    return dict(required="loopres", source=REPO, revision=REVISION, schedule=schedule,
                router=dict(algorithm="loopres-superblock-v1", config=adapter,
                            source_sha256=FILES["loopres_adapter/adapter.safetensors"][1],
                            source_dtype="BF16", stored_dtype="F32", tensors=sorted(router_shapes())))


def read_graph(stream, layers):
    """After the v6 fixed fields. Accept only canonical records for a compiled binding."""
    raw = stream.read(4)
    if len(raw) != 4:
        raise ValueError("missing LR01 metadata length")
    n, = struct.unpack("<I", raw)
    if not 0 < n <= 4096 - stream.tell():
        raise ValueError("invalid LR01 metadata length")
    body = stream.read(n)
    record = json.loads(body)
    router = record.get("router") if isinstance(record, dict) else None
    if not isinstance(router, dict) or body != canonical(graph_record(router.get("config"), layers)):
        raise ValueError("unsupported LR01 schedule or router")
    return record


def requested(args):
    return (args.loopres or (args.download or "").casefold() == REPO.casefold() or
            (args.hf_dir and os.path.lexists(Path(args.hf_dir) / "loopres_adapter")))


def prepare(args, get_retry):
    """Return a checked graph and a lazily verified shard source for the ordinary converter."""
    if not args.loopres:
        raise ValueError("required LoopRes adapter detected. Use --loopres to preserve the repeated graph.")
    if (bool(args.download) == bool(args.hf_dir) or args.gguf or args.tokenizer or args.mtp_from or
            args.draft_model or args.solospec_adapter or args.lora or args.lora_alpha is not None or
            args.jev == "on" or args.dense == "iq4nl"):
        raise ValueError("LoopRes needs one reviewed HF source without graph, tokenizer or draft overrides")
    if args.download and args.download.casefold() != REPO.casefold():
        raise ValueError("unsupported LoopRes source")
    out = Path(args.out).absolute()
    if out.suffix.lower() != ".vklm" or os.path.lexists(out):
        raise ValueError("choose a fresh .vklm path for the required graph package")
    if args.download:
        from huggingface_hub import hf_hub_download
        def get(name):
            return hf_hub_download(REPO, name, revision=REVISION,
                                   local_dir=Path(args.tmp_dir) / ("loopres-" + REVISION))
    else:
        def get(name):
            return str(Path(args.hf_dir) / name)

    def verified(name):
        path = get_retry(get, name) if args.download else get(name)
        size, digest = FILES[name]
        verify_file(path, digest, size)
        return path

    cfg = checked_config(get("config.json"), CONFIG)
    adapter = checked_config(get("loopres_adapter/adapter_config.json"), ADAPTER_CONFIG)
    path = verified("loopres_adapter/adapter.safetensors")
    shapes = router_shapes()
    header, offset = checked_tensors(path, shapes, "BF16")
    metadata = graph_record(adapter, cfg["text_config"]["num_hidden_layers"])
    tok = verified("tokenizer.json")
    template = Path(verified("chat_template.jinja")).read_text(encoding="utf-8")
    shards = sorted(name for name in FILES if name.startswith("model-"))
    if not args.download:
        actual = {p.name for p in Path(args.hf_dir).glob("*.safetensors")}
        if actual != set(shards):
            raise ValueError("missing or extra base shards in the LoopRes snapshot")
    def source():
        for index, name in enumerate(shards, 1):
            print(f"[{index}/{len(shards)}] verifying and converting {name}", flush=True)
            yield verified(name)

    return cfg, tok, template, metadata, (path, offset, header), source()
