"""Read the GGUF header and tensor directory without loading weights.

GGUF version 2 and 3 store string lengths and counts as uint64. Version 3 is
what current llama.cpp writes. The data blob after the tensor directory is
never read, so a multi-gigabyte model only costs a metadata scan.
"""

from __future__ import annotations

import re
import struct
from pathlib import Path
from typing import BinaryIO

from fitvram.errors import FitVramError
from fitvram.profile import LayerWeights, ModelProfile, validate_profile
from fitvram.sizes import EXPERT_TENSOR_PATTERN, tensor_nbytes

GGUF_MAGIC = b"GGUF"
_EXPERT = re.compile(EXPERT_TENSOR_PATTERN)
_LAYER = re.compile(r"^blk\.(\d+)\.")

# Metadata value types. See ggml-org/ggml docs/gguf.md.
_UINT8, _INT8, _UINT16, _INT16 = 0, 1, 2, 3
_UINT32, _INT32, _FLOAT32, _BOOL = 4, 5, 6, 7
_STRING, _ARRAY = 8, 9
_UINT64, _INT64, _FLOAT64 = 10, 11, 12

_MAX_STRING = 64 * 1024 * 1024
_MAX_ARRAY = 5_000_000
_MAX_KV = 1_000_000
_MAX_TENSORS = 1_000_000
_MAX_DIMS = 8


class _Reader:
    def __init__(self, handle: BinaryIO) -> None:
        self.handle = handle

    def exact(self, size: int) -> bytes:
        data = self.handle.read(size)
        if len(data) != size:
            raise FitVramError("GGUF file ended before the tensor directory finished")
        return data

    def u32(self) -> int:
        return struct.unpack("<I", self.exact(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.exact(8))[0]

    def string(self) -> str:
        length = self.u64()
        if length > _MAX_STRING:
            raise FitVramError(f"GGUF string length {length} is not plausible")
        return self.exact(length).decode("utf-8", errors="replace")


def _skip_value(reader: _Reader, value_type: int) -> None:
    if value_type in {_UINT8, _INT8, _BOOL}:
        reader.exact(1)
    elif value_type in {_UINT16, _INT16}:
        reader.exact(2)
    elif value_type in {_UINT32, _INT32, _FLOAT32}:
        reader.exact(4)
    elif value_type in {_UINT64, _INT64, _FLOAT64}:
        reader.exact(8)
    elif value_type == _STRING:
        length = reader.u64()
        if length > _MAX_STRING:
            raise FitVramError(f"GGUF string length {length} is not plausible")
        reader.exact(length)
    elif value_type == _ARRAY:
        elem = reader.u32()
        count = reader.u64()
        if count > _MAX_ARRAY:
            raise FitVramError(f"GGUF array length {count} is not plausible")
        for _ in range(count):
            _skip_value(reader, elem)
    else:
        raise FitVramError(f"unknown GGUF metadata type id {value_type}")


def _read_scalar(reader: _Reader, value_type: int) -> object | None:
    """Return a small scalar, or None when the value is an array or a huge string."""

    if value_type == _UINT8:
        return reader.exact(1)[0]
    if value_type == _INT8:
        return struct.unpack("<b", reader.exact(1))[0]
    if value_type == _BOOL:
        return reader.exact(1)[0] != 0
    if value_type == _UINT16:
        return struct.unpack("<H", reader.exact(2))[0]
    if value_type == _INT16:
        return struct.unpack("<h", reader.exact(2))[0]
    if value_type == _UINT32:
        return reader.u32()
    if value_type == _INT32:
        return struct.unpack("<i", reader.exact(4))[0]
    if value_type == _FLOAT32:
        return struct.unpack("<f", reader.exact(4))[0]
    if value_type == _UINT64:
        return reader.u64()
    if value_type == _INT64:
        return struct.unpack("<q", reader.exact(8))[0]
    if value_type == _FLOAT64:
        return struct.unpack("<d", reader.exact(8))[0]
    if value_type == _STRING:
        text = reader.string()
        if len(text) > 4096:
            return None
        return text
    if value_type == _ARRAY:
        _skip_value(reader, value_type)
        return None
    raise FitVramError(f"unknown GGUF metadata type id {value_type}")


def _as_int(value: object | None) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    return None


def _is_expert(name: str) -> bool:
    return _EXPERT.search(name) is not None


def read_gguf(path: Path) -> ModelProfile:
    with path.open("rb") as handle:
        profile = read_gguf_handle(handle, file_size=path.stat().st_size)
    profile.name = profile.name or path.stem
    profile.source = str(path)
    return profile


def read_gguf_handle(handle: BinaryIO, file_size: int | None = None) -> ModelProfile:
    reader = _Reader(handle)
    magic = reader.exact(4)
    if magic != GGUF_MAGIC:
        raise FitVramError("文件不是 GGUF（文件头没有 GGUF 魔数）。请换一个 .gguf 权重文件。")
    version = reader.u32()
    if version < 2:
        raise FitVramError(f"GGUF version {version} is too old; need version 2 or 3")
    n_tensors = reader.u64()
    n_kv = reader.u64()
    if n_tensors > _MAX_TENSORS or n_kv > _MAX_KV:
        raise FitVramError("GGUF counts are not plausible")

    metadata: dict[str, object] = {}
    for _ in range(n_kv):
        key = reader.string()
        value_type = reader.u32()
        # Tokenizer arrays are large and unused for offload planning.
        if value_type == _ARRAY or key.startswith("tokenizer."):
            _skip_value(reader, value_type)
            continue
        metadata[key] = _read_scalar(reader, value_type)

    arch = metadata.get("general.architecture")
    if not isinstance(arch, str) or not arch:
        raise FitVramError("GGUF is missing general.architecture")

    layers: dict[int, LayerWeights] = {}
    input_dense = input_expert = 0
    output_dense = output_expert = 0
    other_dense = other_expert = 0

    for _ in range(n_tensors):
        name = reader.string()
        n_dims = reader.u32()
        if n_dims > _MAX_DIMS:
            raise FitVramError(f"tensor {name!r} has {n_dims} dimensions")
        n_elements = 1
        for _dim in range(n_dims):
            dim = reader.u64()
            n_elements *= dim
        type_id = reader.u32()
        reader.u64()  # offset into the data blob; the blob itself is not read
        nbytes = tensor_nbytes(n_elements, type_id)
        expert = _is_expert(name)
        layer_match = _LAYER.match(name)
        if layer_match:
            index = int(layer_match.group(1))
            bucket = layers.setdefault(index, LayerWeights())
            if expert:
                bucket.expert_bytes += nbytes
            else:
                bucket.dense_bytes += nbytes
        elif name.startswith("token_embd"):
            if expert:
                input_expert += nbytes
            else:
                input_dense += nbytes
        elif name.startswith("output"):
            if expert:
                output_expert += nbytes
            else:
                output_dense += nbytes
        else:
            if expert:
                other_expert += nbytes
            else:
                other_dense += nbytes

    meta_layers = _as_int(metadata.get(f"{arch}.block_count")) or 0
    n_from_tensors = (max(layers) + 1) if layers else 0
    n_layers = max(meta_layers, n_from_tensors)
    if n_layers < 1:
        raise FitVramError("GGUF has no repeating layers (no block_count and no blk.N tensors)")

    layer_rows = [layers.get(index, LayerWeights()) for index in range(n_layers)]
    n_embd = _as_int(metadata.get(f"{arch}.embedding_length")) or 0
    n_heads = _as_int(metadata.get(f"{arch}.attention.head_count")) or 0
    n_kv = _as_int(metadata.get(f"{arch}.attention.head_count_kv")) or n_heads
    key_len = _as_int(metadata.get(f"{arch}.attention.key_length"))
    value_len = _as_int(metadata.get(f"{arch}.attention.value_length"))
    if key_len is None and n_embd and n_heads and n_embd % n_heads == 0:
        key_len = n_embd // n_heads
    if not n_embd or not n_heads or not key_len:
        raise FitVramError(
            "GGUF is missing attention metadata "
            f"({arch}.embedding_length, {arch}.attention.head_count, key length). "
            "The planner needs those fields to size the KV cache."
        )

    name = metadata.get("general.name")
    sliding = _as_int(metadata.get(f"{arch}.attention.sliding_window"))
    if sliding is not None and sliding <= 0:
        sliding = None
    profile = ModelProfile(
        name=name if isinstance(name, str) else "",
        architecture=arch,
        n_layers=n_layers,
        n_embd=n_embd,
        n_heads=n_heads,
        n_kv_heads=n_kv,
        head_dim=key_len,
        value_dim=value_len,
        context_length=_as_int(metadata.get(f"{arch}.context_length")),
        sliding_window=sliding,
        expert_count=_as_int(metadata.get(f"{arch}.expert_count")) or 0,
        expert_used_count=_as_int(metadata.get(f"{arch}.expert_used_count")) or 0,
        layers=layer_rows,
        input_dense_bytes=input_dense,
        input_expert_bytes=input_expert,
        output_dense_bytes=output_dense,
        output_expert_bytes=output_expert,
        other_dense_bytes=other_dense,
        other_expert_bytes=other_expert,
        file_size=file_size,
        source="gguf",
    )
    if version > 3:
        profile.notes.append(
            f"GGUF 版本 {version} 比本工具按版本 3 实现的读取器新，已按版本 3 的字段宽度解析。"
        )
    validate_profile(profile)
    return profile
