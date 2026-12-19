#!/usr/bin/env python3
"""Inspect a local Sherpa ONNX transducer bundle without importing its runtime."""

import argparse
from collections import Counter
import hashlib
import json
import mmap
from pathlib import Path


# Field numbers follow onnx.proto. Only the messages needed for inspection
# are visited. The mmap is read-only, and tensor payloads are skipped.
def varint(data, cursor, end):
    value = 0
    for shift in range(0, 64, 7):
        if cursor >= end:
            raise ValueError("truncated protobuf varint")
        byte = data[cursor]
        cursor += 1
        if shift == 63 and byte > 1:
            raise ValueError("protobuf varint exceeds 64 bits")
        value |= (byte & 127) << shift
        if byte < 128:
            return value, cursor
    raise ValueError("invalid protobuf varint")


def fields(data, start, end):
    cursor = start
    while cursor < end:
        tag, cursor = varint(data, cursor, end)
        number, wire = tag >> 3, tag & 7
        if not 0 < number < (1 << 29):
            raise ValueError("invalid protobuf field number")
        if wire == 0:
            value, cursor = varint(data, cursor, end)
            yield number, wire, value
            continue
        if wire == 2:
            length, cursor = varint(data, cursor, end)
        elif wire == 1:
            length = 8
        elif wire == 5:
            length = 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")
        next_cursor = cursor + length
        if next_cursor > end:
            raise ValueError("protobuf field extends beyond its message")
        yield number, wire, (cursor, next_cursor)
        cursor = next_cursor


def contents(data, span):
    return {(number, wire): value for number, wire, value in fields(data, *span)}


def string(data, span):
    if span is None:
        return ""
    start, end = span
    if end - start > 1024 * 1024:
        raise ValueError("ONNX string exceeds 1 MiB")
    return data[start:end].decode("utf-8")


def value_info(data, span):
    info = contents(data, span)
    result = {"name": string(data, info.get((1, 2)))}
    if (2, 2) not in info:
        return result
    tensor_span = contents(data, info[(2, 2)]).get((1, 2))
    if tensor_span is None:
        return result
    tensor = contents(data, tensor_span)
    result["element_type"] = tensor.get((1, 0))
    if (2, 2) in tensor:
        shape = []
        for number, wire, dim in fields(data, *tensor[(2, 2)]):
            if (number, wire) == (1, 2):
                dimension = contents(data, dim)
                value = dimension.get((1, 0))
                if value is not None and value >= 2**63:
                    value -= 2**64
                if (2, 2) in dimension:
                    value = string(data, dimension[(2, 2)])
                shape.append(value)
        result["shape"] = shape
    return result


def inspect_graph(data, span):
    operators = Counter()
    initializer_types = Counter()
    external = 0
    inputs, outputs = [], []
    for number, wire, value in fields(data, *span):
        if wire != 2:
            continue
        if number == 1:  # NodeProto
            node = contents(data, value)
            domain = string(data, node.get((7, 2))) or "ai.onnx"
            operator = string(data, node.get((4, 2)))
            if not operator:
                raise ValueError("ONNX node missing its operator type")
            operators[f"{domain}::{operator}"] += 1
        elif number == 5:  # Dense TensorProto initializers
            tensor = contents(data, value)
            initializer_types[str(tensor.get((2, 0), 0))] += 1
            external += tensor.get((14, 0)) == 1
        elif number == 11:
            inputs.append(value_info(data, value))
        elif number == 12:
            outputs.append(value_info(data, value))
    return {"inputs": inputs, "outputs": outputs, "operators": dict(operators),
            "initializer_element_types": dict(initializer_types),
            "external_dense_initializers": external}


def inspect_model(data, size):
    result = {"bytes": size, "opsets": {}, "metadata": {}}
    for number, wire, value in fields(data, 0, size):
        if (number, wire) == (1, 0):
            result["ir_version"] = value
        if wire != 2:
            continue
        if number == 2:
            result["producer"] = string(data, value)
        elif number == 7:
            if "graph" in result:
                raise ValueError("ONNX model contains multiple top-level graphs")
            result["graph"] = inspect_graph(data, value)
        elif number == 8:
            opset = contents(data, value)
            domain = string(data, opset.get((1, 2))) or "ai.onnx"
            result["opsets"][domain] = opset.get((2, 0))
        elif number == 14:
            metadata = contents(data, value)
            key = string(data, metadata.get((1, 2)))
            if key in result["metadata"]:
                raise ValueError(f"duplicate ONNX metadata key {key!r}")
            result["metadata"][key] = string(data, metadata.get((2, 2)))
    if not result.get("ir_version") or "graph" not in result:
        raise ValueError("expected an ONNX ModelProto with IR version and graph")
    return result


def inspect_onnx(path, hash_file):
    with path.open("rb") as source, mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as data:
        report = inspect_model(data, len(data))
        if hash_file:
            report["sha256"] = hashlib.sha256(data).hexdigest()
        return report


def inspect_tokens(path, hash_file):
    count = 0
    ids = set()
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            row = line.rsplit(maxsplit=1)
            if not row or not row[-1].isascii() or not row[-1].isdecimal():
                raise ValueError(f"invalid token ID at line {line_number}")
            token_id = int(row[-1])
            if token_id in ids:
                raise ValueError(f"duplicate token ID {token_id}")
            ids.add(token_id)
            count += 1
    if not ids:
        raise ValueError("empty token inventory")
    result = {"bytes": path.stat().st_size, "tokens": count, "min_id": min(ids), "max_id": max(ids)}
    if hash_file:
        with path.open("rb") as source:
            result["sha256"] = hashlib.file_digest(source, "sha256").hexdigest()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory containing the INT8 ONNX graphs and tokens.txt")
    parser.add_argument("--sha256", action="store_true", help="also read all tensor payloads to hash the files")
    args = parser.parse_args()
    report = {}
    for name in ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"):
        try:
            path = args.directory / name
            read = inspect_tokens if name == "tokens.txt" else inspect_onnx
            report[name] = read(path, args.sha256)
        except (OSError, ValueError, OverflowError) as error:
            parser.exit(1, f"{name}: {error}\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
