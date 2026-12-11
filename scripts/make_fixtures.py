#!/usr/bin/env python3
"""Build the tiny ONNX fixtures committed under tests/fixtures/.

No third-party packages: this writes ONNX protobuf directly (IR version 7,
opset 11). Re-run from the repo root after changing the graph or the vocab.

  python3 scripts/make_fixtures.py

mini.onnx
  inputs:  input_ids int64[batch,seq], attention_mask int64[batch,seq]
  output:  hidden float32[batch,seq,4]
  hidden = (token + sum_t token_t * mask_t) * mask
  token = Gather(weight, input_ids)

scale.onnx
  input:   x float32[n]
  output:  y = x * 2
"""

from __future__ import annotations

import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "fixtures"

VOCAB = [
    "[PAD]",
    "[UNK]",
    "[CLS]",
    "[SEP]",
    "[MASK]",
    "!",
    ",",
    ".",
    "?",
    "，",
    "。",
    "！",
    "、",
    "hello",
    "world",
    "##ing",
    "你",
    "好",
    "世",
    "界",
    "智",
    "能",
    "客",
    "服",
    "中",
    "文",
]

PUNCT = {"!", ",", ".", "?", "，", "。", "！", "、"}
ENGLISH = {"hello", "world", "##ing"}
HIDDEN = 4


def row(token: str) -> list[float]:
    if token in ("[PAD]", "[SEP]", "[MASK]"):
        return [0.0, 0.0, 0.0, 0.0]
    if token == "[UNK]":
        return [0.0, 0.0, 0.0, 1.0]
    if token == "[CLS]":
        return [0.0, 0.0, 1.0, 0.0]
    if token in PUNCT:
        return [0.0, 0.0, 0.0, 0.25]
    if token in ENGLISH:
        return [0.0, 1.0, 0.0, 0.0]
    return [1.0, 0.0, 0.0, 0.0]


def varint(n: int) -> bytes:
    if n < 0:
        n &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def key(field: int, wire: int) -> bytes:
    return varint((field << 3) | wire)


def field_varint(field: int, n: int) -> bytes:
    return key(field, 0) + varint(n)


def field_bytes(field: int, payload: bytes) -> bytes:
    return key(field, 2) + varint(len(payload)) + payload


def field_str(field: int, text: str) -> bytes:
    return field_bytes(field, text.encode("utf-8"))


def attr_int(name: str, value: int) -> bytes:
    # AttributeProto: name=1, i=3, type=20 (INT = 2)
    return field_str(1, name) + field_varint(3, value) + field_varint(20, 2)


def attr_ints(name: str, values: list[int]) -> bytes:
    # type INTS = 7; repeated int64 ints = 8 (not packed)
    body = field_str(1, name) + field_varint(20, 7)
    for value in values:
        body += field_varint(8, value)
    return body


def tensor(name: str, dims: list[int], values: list[float]) -> bytes:
    body = b""
    for dim in dims:
        body += field_varint(1, dim)
    body += field_varint(2, 1)  # FLOAT
    body += field_str(8, name)
    raw = struct.pack("<" + "f" * len(values), *values)
    body += field_bytes(9, raw)
    return body


def dim_param(name: str) -> bytes:
    return field_str(2, name)


def dim_value(n: int) -> bytes:
    return field_varint(1, n)


def shape(dims: list[bytes]) -> bytes:
    body = b""
    for dim in dims:
        body += field_bytes(1, dim)
    return body


def value_info(name: str, elem_type: int, dims: list[bytes]) -> bytes:
    tensor_type = field_varint(1, elem_type) + field_bytes(2, shape(dims))
    type_proto = field_bytes(1, tensor_type)  # TypeProto.tensor_type
    return field_str(1, name) + field_bytes(2, type_proto)


def node(op: str, inputs: list[str], outputs: list[str], attrs: list[bytes], name: str) -> bytes:
    body = b""
    for item in inputs:
        body += field_str(1, item)
    for item in outputs:
        body += field_str(2, item)
    body += field_str(3, name)
    body += field_str(4, op)
    for attr in attrs:
        body += field_bytes(5, attr)
    return body


def graph(name: str, nodes: list[bytes], initializers: list[bytes], inputs: list[bytes], outputs: list[bytes]) -> bytes:
    body = b""
    for item in nodes:
        body += field_bytes(1, item)
    body += field_str(2, name)
    for item in initializers:
        body += field_bytes(5, item)
    for item in inputs:
        body += field_bytes(11, item)
    for item in outputs:
        body += field_bytes(12, item)
    return body


def model(graph_bytes: bytes) -> bytes:
    opset = field_varint(2, 11)  # default domain, opset 11
    body = field_varint(1, 7)  # IR_VERSION_2020_5_8
    body += field_str(2, "aura-onnx")
    body += field_str(3, "0")
    body += field_bytes(7, graph_bytes)
    body += field_bytes(8, opset)
    return body


def write(path: Path, payload: bytes) -> None:
    path.write_bytes(payload)
    if len(payload) >= 10_000:
        raise SystemExit(f"{path} is {len(payload)} bytes, fixture must stay under 10KB")
    print(f"wrote {path.relative_to(ROOT)} ({len(payload)} bytes)")


def build_mini() -> None:
    weights: list[float] = []
    for token in VOCAB:
        weights.extend(row(token))
    batch = dim_param("batch")
    seq = dim_param("seq")
    hidden = dim_value(HIDDEN)
    nodes = [
        node("Gather", ["weight", "input_ids"], ["token_emb"], [attr_int("axis", 0)], "gather"),
        node("Cast", ["attention_mask"], ["mask_f"], [attr_int("to", 1)], "cast_mask"),
        node("Unsqueeze", ["mask_f"], ["mask_u"], [attr_ints("axes", [2])], "unsqueeze_mask"),
        node("Mul", ["token_emb", "mask_u"], ["masked"], [], "mask_tokens"),
        node("ReduceSum", ["masked"], ["content"], [attr_ints("axes", [1]), attr_int("keepdims", 1)], "sum_content"),
        node("Add", ["token_emb", "content"], ["summed"], [], "add_content"),
        node("Mul", ["summed", "mask_u"], ["hidden"], [], "mask_hidden"),
    ]
    g = graph(
        "mini",
        nodes,
        [tensor("weight", [len(VOCAB), HIDDEN], weights)],
        [
            value_info("input_ids", 7, [batch, seq]),
            value_info("attention_mask", 7, [batch, seq]),
        ],
        [value_info("hidden", 1, [batch, seq, hidden])],
    )
    write(OUT / "mini.onnx", model(g))


def build_scale() -> None:
    n = dim_param("n")
    nodes = [node("Mul", ["x", "two"], ["y"], [], "times_two")]
    g = graph(
        "scale",
        nodes,
        [tensor("two", [1], [2.0])],
        [value_info("x", 1, [n])],
        [value_info("y", 1, [n])],
    )
    write(OUT / "scale.onnx", model(g))


def build_vocab() -> None:
    path = OUT / "vocab.txt"
    path.write_text("\n".join(VOCAB) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)} ({len(VOCAB)} tokens)")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    build_vocab()
    build_mini()
    build_scale()


if __name__ == "__main__":
    main()
