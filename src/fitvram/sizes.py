"""Byte sizes for GGUF tensor types and KV cache types.

Quant block sizes match ggml-org/llama.cpp gguf-py GGML_QUANT_SIZES
(block elements, block bytes). KV types are the ones llama.cpp accepts for
`--cache-type-k` and `--cache-type-v`.
"""

from __future__ import annotations

from fitvram.errors import FitVramError

MIB = 1024 * 1024
GIB = 1024 * MIB

# ggml type id -> (elements per block, bytes per block)
QUANT_SIZES: dict[int, tuple[int, int]] = {
    0: (1, 4),  # F32
    1: (1, 2),  # F16
    2: (32, 18),  # Q4_0
    3: (32, 20),  # Q4_1
    6: (32, 22),  # Q5_0
    7: (32, 24),  # Q5_1
    8: (32, 34),  # Q8_0
    9: (32, 36),  # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110),  # Q3_K
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    15: (256, 292),  # Q8_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),  # IQ4_NL
    21: (256, 110),  # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136),  # IQ4_XS
    24: (1, 1),  # I8
    25: (1, 2),  # I16
    26: (1, 4),  # I32
    27: (1, 8),  # I64
    28: (1, 8),  # F64
    29: (256, 56),  # IQ1_M
    30: (1, 2),  # BF16
    34: (256, 54),  # TQ1_0
    35: (256, 66),  # TQ2_0
    39: (32, 17),  # MXFP4
    40: (64, 36),  # NVFP4
    41: (128, 18),  # Q1_0
    42: (64, 18),  # Q2_0
    43: (1, 1),  # F8_E4M3
}

# llama.cpp --cache-type-k / --cache-type-v
KV_SIZES: dict[str, tuple[int, int]] = {
    "f32": (1, 4),
    "f16": (1, 2),
    "bf16": (1, 2),
    "f8_e4m3": (1, 1),
    "q8_0": (32, 34),
    "q4_0": (32, 18),
    "q4_1": (32, 20),
    "iq4_nl": (32, 18),
    "q5_0": (32, 22),
    "q5_1": (32, 24),
}

# Same pattern llama.cpp uses for --cpu-moe (common/common.h LLM_FFN_EXPS_REGEX).
EXPERT_TENSOR_PATTERN = r"\.ffn_(?:up|down|gate_up|gate)_(?:ch)?exps"


def tensor_nbytes(n_elements: int, type_id: int) -> int:
    if n_elements < 0:
        raise FitVramError(f"tensor has a negative element count ({n_elements})")
    try:
        block, block_bytes = QUANT_SIZES[type_id]
    except KeyError as exc:
        raise FitVramError(
            f"GGUF tensor type id {type_id} is not in the size table this version of fitvram knows. "
            "The file may use a quant added after the pinned llama.cpp build."
        ) from exc
    if n_elements == 0:
        return 0
    blocks = (n_elements + block - 1) // block
    return blocks * block_bytes


def kv_bytes_per_token(n_elements: int, cache_type: str) -> int:
    try:
        block, block_bytes = KV_SIZES[cache_type]
    except KeyError as exc:
        known = ", ".join(sorted(KV_SIZES))
        raise FitVramError(
            f"unknown KV cache type {cache_type!r}; expected one of {known}"
        ) from exc
    if n_elements < 0:
        raise FitVramError("negative KV element count")
    blocks = (n_elements + block - 1) // block
    return blocks * block_bytes


def kv_needs_flash_attn(cache_type: str) -> bool:
    return cache_type not in {"f16", "bf16", "f32"}
