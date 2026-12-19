#!/usr/bin/env python3
"""Bounded, read-only GGUF/Qwen preflight. Inspection does not imply runnability."""
import argparse
import collections
import os
import stat
import struct
import re

MAX_SHARDS = 64
MAX_HEADER = 256 << 20
MAX_TENSORS = 50_000
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f",
           7: "?", 10: "Q", 11: "q", 12: "d"}
STRINGS = {"general.architecture", "tokenizer.ggml.model", "tokenizer.ggml.pre"}
SPLITS = {"split.no", "split.count", "split.tensors.count"}
ARRAYS = {"tokenizer.ggml.tokens": 8, "tokenizer.ggml.merges": 8, "tokenizer.ggml.token_type": 5}


def siblings(path):
    root, name = os.path.split(os.path.abspath(path))
    root = os.path.realpath(root)
    match = re.fullmatch(r"(.+)-(\d{5})-of-(\d{5})(\.gguf)", name, re.I)
    if not match:
        return root, [name]
    stem, current, count, suffix = match.groups()
    if not 1 <= int(current) <= int(count) <= MAX_SHARDS:
        raise ValueError("invalid split number or over 64 shards")
    return root, [f"{stem}-{i:05d}-of-{count}{suffix}" for i in range(1, int(count)+1)]


def directory(f, budget, names, types):
    """Read descriptors only. Skip string and numeric array contents in place."""
    def take(n, skip=False):
        if n > budget - f.tell():
            raise ValueError("truncated directory or inspection budget exceeded")
        if skip:
            f.seek(n, os.SEEK_CUR)
            return
        data = f.read(n)
        if len(data) != n:
            raise ValueError("truncated GGUF directory")
        return data

    def num(fmt):
        return struct.unpack("<"+fmt, take(struct.calcsize("<"+fmt)))[0]

    def string(keep):
        length = num("Q")
        if keep and length > 1024:
            raise ValueError("oversized metadata identifier")
        data = take(length, skip=not keep)
        if keep:
            value = data.decode("utf-8")
            if not value or not value.isprintable():
                raise ValueError("invalid identifier")
            return value

    if take(4) != b"GGUF" or num("I") not in (2, 3):
        raise ValueError("expected little-endian GGUF v2/v3")
    nt, nkv = num("Q"), num("Q")
    if nt + len(names) > MAX_TENSORS or nkv > 25_000:
        raise ValueError("excessive tensor or metadata count")
    seen, fields = set(), {}
    for _ in range(nkv):
        key, kind = string(True), num("I")
        if key in seen:
            raise ValueError("duplicate metadata key")
        seen.add(key)
        if ((key in STRINGS and kind != 8) or (key in ARRAYS and kind != 9)
                or (key in SPLITS and kind not in (0, 1, 2, 3, 4, 5, 10, 11))):
            raise ValueError("wrong metadata type for "+key)
        if kind == 8:
            value = string(key in STRINGS)
        elif kind == 9:
            element, value = num("I"), num("Q")
            if key in ARRAYS and element != ARRAYS[key]:
                raise ValueError("wrong tokenizer array type")
            if element == 8:
                if value > 1_000_000:
                    raise ValueError("excessive string array count")
                for _ in range(value):
                    string(False)
            elif element in SCALARS:
                take(value * struct.calcsize("<"+SCALARS[element]), skip=True)
            else:
                raise ValueError("unsupported GGUF array element type")
        elif kind in SCALARS:
            value = num(SCALARS[kind])
        else:
            raise ValueError("unsupported metadata type")
        if key in ARRAYS or key in STRINGS or key in SPLITS:
            fields[key] = value
    for _ in range(nt):
        name, dims = string(True), num("I")
        if name in names or not 1 <= dims <= 4:
            raise ValueError("duplicate tensor name or invalid dimension count")
        names.add(name)
        for _ in range(dims):
            if not num("Q"):
                raise ValueError("zero tensor dimension")
        types[num("I")] += 1
        take(8, skip=True)  # offset, no payload validation or reads
    return fields


def inspect(path):
    root, files = siblings(path)
    names, types, kv = set(), collections.Counter(), {}
    sizes = []
    remaining = MAX_HEADER
    for i, name in enumerate(files):
        real = os.path.realpath(os.path.join(root, name))
        if os.path.dirname(real) != root or not stat.S_ISREG(os.stat(real).st_mode):
            raise ValueError("expected regular files in one directory")
        with open(real, "rb") as f:
            size = os.fstat(f.fileno()).st_size
            sizes.append(size)
            fields = directory(f, min(size, remaining), names, types)
            remaining -= f.tell()
        required = len(files) > 1
        if (fields.pop("split.no", None if required else 0) != i or
                fields.pop("split.count", None if required else 1) != len(files)):
            raise ValueError("split metadata disagrees with file numbering")
        for key, value in fields.items():
            if kv.setdefault(key, value) != value:
                raise ValueError("inconsistent split metadata for "+key)
    if kv.get("split.tensors.count", len(names)) != len(names):
        raise ValueError("declared tensor count disagrees with directory")
    arch = kv.get("general.architecture", "?")
    qwen = arch.lower().startswith("qwen")

    def present(*keys):
        return any(k in names for k in keys)

    groups = {
        "embedding": present("token_embd.weight"),
        "output": present("output.weight", "lm_head.weight"),
        "output_norm": present("output_norm.weight"),
        "attention": any("attn_" in n or ".attn_" in n for n in names),
        "delta_net": any(any(s in n for s in ("ssm_", "linear_attn", "conv1d", "recurrent")) for n in names),
        "mlp_or_experts": any("ffn_" in n or "mlp." in n for n in names),
    }
    tok = {key.rsplit(".", 1)[1]: kv.get(key, 0) for key in ARRAYS}
    tok.update(model=kv.get("tokenizer.ggml.model"), pre=kv.get("tokenizer.ggml.pre"))
    tok["ready_metadata"] = bool(tok["tokens"] and tok["model"])
    print("Directory inspection only. Payloads, tokenizer parity and runtime support are unchecked.")
    print("Architecture: %s" % arch)
    print("Files: %d, total bytes: %d" % (len(files), sum(sizes)))
    for name, size in zip(files, sizes):
        print("  %r: %d bytes" % (name, size))
    print("Tensor manifest: %d tensors" % len(names))
    print("GGUF tensor types: %s" % (", ".join("%s=%d" % (type_name(q), n) for q, n in sorted(types.items())) or "none"))
    print("K-quant tensors: %d" % sum(n for q, n in types.items() if q in (10, 11, 12, 13, 14, 15)))
    if qwen:
        print("Qwen tensor groups: %s" % ", ".join("%s=%s" % (k, "present" if v else "missing") for k, v in groups.items()))
        print("Tokenizer metadata: tokens=%d, token_type=%d, merges=%d, model=%s, pre=%s; readiness=%s" % (
            tok["tokens"], tok["token_type"], tok["merges"], tok["model"] or "missing", tok["pre"] or "missing",
            "metadata present" if tok["ready_metadata"] else "incomplete"))
    else:
        print("Qwen preflight: architecture is not identified as Qwen; Qwen group checks skipped.")


def type_name(q):
    # GGML type ids used by the GGUF format.
    return {0:"F32",1:"F16",2:"Q4_0",3:"Q4_1",6:"Q5_0",7:"Q5_1",8:"Q8_0",9:"Q8_1",
            10:"Q2_K",11:"Q3_K",12:"Q4_K",13:"Q5_K",14:"Q6_K",15:"Q8_K",16:"IQ2_XXS",
            17:"IQ2_XS",18:"IQ3_XXS",19:"IQ1_S",20:"IQ4_NL",21:"IQ3_S",22:"IQ2_S",
            23:"IQ4_XS",24:"I8",25:"I16",26:"I32",27:"I64",28:"F64",29:"IQ1_M",
            30:"BF16"}.get(q, "type%d" % q)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("file", help="one explicit local GGUF file; split siblings are discovered")
    args = ap.parse_args()
    try:
        inspect(args.file)
    except (OSError, ValueError, KeyError, struct.error, OverflowError) as e:
        ap.error(str(e))


if __name__ == "__main__":
    main()
