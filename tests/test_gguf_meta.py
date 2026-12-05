"""Synthetic GGUF headers. The weight blob is never written."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

from fitvram.errors import FitVramError
from fitvram.gguf_meta import read_gguf
from fitvram.hardware import Machine
from fitvram.planner import PlanOptions, plan
from fitvram.sizes import MIB


def _u32(value: int) -> bytes:
    return struct.pack("<I", value)


def _u64(value: int) -> bytes:
    return struct.pack("<Q", value)


def _string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return _u64(len(raw)) + raw


def _meta_string(key: str, value: str) -> bytes:
    return _string(key) + _u32(8) + _string(value)


def _meta_u32(key: str, value: int) -> bytes:
    return _string(key) + _u32(4) + _u32(value)


def _tensor(name: str, dims: list[int], type_id: int, offset: int) -> bytes:
    blob = _string(name) + _u32(len(dims))
    for dim in dims:
        blob += _u64(dim)
    blob += _u32(type_id) + _u64(offset)
    return blob


def _write(path: Path, meta: list[bytes], tensors: list[bytes], version: int = 3) -> None:
    payload = b"".join(meta) + b"".join(tensors)
    header = b"GGUF" + _u32(version) + _u64(len(tensors)) + _u64(len(meta)) + payload
    path.write_bytes(header)


class GGUFTests(unittest.TestCase):
    def test_reads_layers_experts_and_embeddings(self) -> None:
        meta = [
            _meta_string("general.architecture", "llama"),
            _meta_string("general.name", "tiny"),
            _meta_u32("llama.block_count", 2),
            _meta_u32("llama.embedding_length", 64),
            _meta_u32("llama.attention.head_count", 4),
            _meta_u32("llama.attention.head_count_kv", 2),
            _meta_u32("llama.context_length", 128),
            _meta_u32("llama.expert_count", 4),
            _meta_u32("llama.expert_used_count", 1),
            _meta_u32("llama.attention.sliding_window", 32),
        ]
        tensors = [
            _tensor("blk.0.attn_q.weight", [64, 64], 0, 0),  # F32 dense
            _tensor("blk.0.ffn_down_shexp.weight", [8, 8], 0, 0),  # shared expert stays dense
            _tensor("blk.1.ffn_gate_exps.weight", [32, 64], 1, 0),  # F16 experts
            _tensor("blk.1.ffn_gate_up_exps.weight", [4, 4], 1, 0),
            _tensor("token_embd.weight", [64, 10], 0, 0),
            _tensor("output.weight", [64, 8], 0, 0),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.gguf"
            _write(path, meta, tensors)
            profile = read_gguf(path)
            file_size = path.stat().st_size
        self.assertEqual(profile.file_size, file_size)
        self.assertEqual(profile.architecture, "llama")
        self.assertEqual(profile.name, "tiny")
        self.assertEqual(profile.n_layers, 2)
        self.assertEqual(profile.n_kv_heads, 2)
        self.assertEqual(profile.head_dim, 16)
        self.assertEqual(profile.context_length, 128)
        self.assertEqual(profile.sliding_window, 32)
        self.assertEqual(profile.expert_count, 4)
        self.assertEqual(profile.expert_used_count, 1)
        self.assertEqual(profile.layers[0].dense_bytes, 64 * 64 * 4 + 8 * 8 * 4)
        self.assertEqual(profile.layers[0].expert_bytes, 0)
        self.assertEqual(profile.layers[1].expert_bytes, 32 * 64 * 2 + 4 * 4 * 2)
        self.assertEqual(profile.layers[1].dense_bytes, 0)
        self.assertEqual(profile.input_dense_bytes, 64 * 10 * 4)
        self.assertEqual(profile.output_dense_bytes, 64 * 8 * 4)

    def test_version_2_header_uses_the_same_widths(self) -> None:
        meta = [
            _meta_string("general.architecture", "llama"),
            _meta_u32("llama.block_count", 1),
            _meta_u32("llama.embedding_length", 32),
            _meta_u32("llama.attention.head_count", 4),
            _meta_u32("llama.attention.key_length", 8),
        ]
        tensors = [_tensor("blk.0.attn_q.weight", [32, 32], 1, 0)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v2.gguf"
            _write(path, meta, tensors, version=2)
            profile = read_gguf(path)
        self.assertEqual(profile.n_layers, 1)
        self.assertEqual(profile.head_dim, 8)
        self.assertEqual(profile.layers[0].dense_bytes, 32 * 32 * 2)

    def test_bad_magic_and_unknown_type(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "nope.bin"
            bad.write_bytes(b"NOTGGUFDATA")
            with self.assertRaises(FitVramError):
                read_gguf(bad)
            unknown = Path(tmp) / "unknown.gguf"
            meta = [
                _meta_string("general.architecture", "llama"),
                _meta_u32("llama.block_count", 1),
                _meta_u32("llama.embedding_length", 32),
                _meta_u32("llama.attention.head_count", 4),
            ]
            _write(unknown, meta, [_tensor("blk.0.attn_q.weight", [32, 32], 99, 0)])
            with self.assertRaises(FitVramError):
                read_gguf(unknown)

    def test_planner_accepts_a_parsed_header(self) -> None:
        meta = [
            _meta_string("general.architecture", "llama"),
            _meta_string("general.name", "tiny"),
            _meta_u32("llama.block_count", 2),
            _meta_u32("llama.embedding_length", 64),
            _meta_u32("llama.attention.head_count", 4),
            _meta_u32("llama.attention.head_count_kv", 2),
            _meta_u32("llama.context_length", 128),
        ]
        tensors = [
            _tensor("token_embd.weight", [64, 32], 0, 0),
            _tensor("blk.0.attn_q.weight", [64, 64], 0, 0),
            _tensor("blk.1.attn_q.weight", [64, 64], 0, 0),
            _tensor("output.weight", [64, 64], 0, 0),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.gguf"
            _write(path, meta, tensors)
            profile = read_gguf(path)
        box = Machine(
            vram_total_bytes=256 * MIB,
            vram_free_bytes=None,
            ram_total_bytes=1024 * MIB,
            ram_available_bytes=None,
            gpu_count=1,
            gpu_name="mock",
        )
        result = plan(profile, box, PlanOptions(context=128, vram_reserve_mib=0, ram_reserve_mib=0))
        self.assertTrue(result.within_budget)
        self.assertEqual(result.n_layers, 2)
        self.assertEqual(result.model_name, "tiny")
        self.assertEqual(result.n_gpu_layers_arg, "all")
        self.assertGreater(result.ram_weight_bytes, 0)


if __name__ == "__main__":
    unittest.main()
