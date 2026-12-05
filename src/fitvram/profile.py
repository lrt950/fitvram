"""Model shape used by the offload planner.

A profile comes from a GGUF header or from explicit sizes (tests and
`--model-gib`). Weight bytes are the quantized tensor payload, not the
file's metadata or alignment padding.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from fitvram.errors import FitVramError


@dataclass
class LayerWeights:
    """One repeating transformer block."""

    dense_bytes: int = 0
    expert_bytes: int = 0


@dataclass
class ModelProfile:
    """Weights grouped the way llama.cpp places them on devices.

    llama.cpp (current source) always leaves the input embedding on the CPU.
    `-ngl N` counts the output layer as one slot and the remaining slots as
    the last repeating blocks. Expert tensors named like `ffn_*_exps` move
    to the CPU when `--cpu-moe` is set.
    """

    name: str
    architecture: str
    n_layers: int
    n_embd: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    layers: list[LayerWeights]
    value_dim: int | None = None
    context_length: int | None = None
    sliding_window: int | None = None
    expert_count: int = 0
    expert_used_count: int = 0
    input_dense_bytes: int = 0
    input_expert_bytes: int = 0
    output_dense_bytes: int = 0
    output_expert_bytes: int = 0
    other_dense_bytes: int = 0
    other_expert_bytes: int = 0
    file_size: int | None = None
    source: str = "synthetic"
    notes: list[str] = field(default_factory=list)

    @property
    def value_head_dim(self) -> int:
        return self.head_dim if self.value_dim is None else self.value_dim

    def has_experts(self) -> bool:
        if self.expert_count > 0:
            return True
        if self.input_expert_bytes or self.output_expert_bytes or self.other_expert_bytes:
            return True
        return any(layer.expert_bytes > 0 for layer in self.layers)

    def weight_bytes(self) -> int:
        total = (
            self.input_dense_bytes
            + self.input_expert_bytes
            + self.output_dense_bytes
            + self.output_expert_bytes
            + self.other_dense_bytes
            + self.other_expert_bytes
        )
        for layer in self.layers:
            total += layer.dense_bytes + layer.expert_bytes
        return total


def validate_profile(profile: ModelProfile) -> None:
    if profile.n_layers < 1:
        raise FitVramError("the model needs at least one repeating layer")
    if len(profile.layers) != profile.n_layers:
        raise FitVramError(
            f"layer table has {len(profile.layers)} rows but n_layers is {profile.n_layers}"
        )
    if profile.n_heads < 1 or profile.n_kv_heads < 1 or profile.head_dim < 1:
        raise FitVramError(
            "attention shape is incomplete (heads, kv heads, and head dimension are required)"
        )
    if profile.value_head_dim < 1:
        raise FitVramError("value head dimension must be positive")
    if profile.context_length is not None and profile.context_length < 1:
        raise FitVramError("model context length must be positive")
    fields = (
        profile.input_dense_bytes,
        profile.input_expert_bytes,
        profile.output_dense_bytes,
        profile.output_expert_bytes,
        profile.other_dense_bytes,
        profile.other_expert_bytes,
    )
    if any(value < 0 for value in fields):
        raise FitVramError("weight sizes cannot be negative")
    for index, layer in enumerate(profile.layers):
        if layer.dense_bytes < 0 or layer.expert_bytes < 0:
            raise FitVramError(f"layer {index} has a negative weight size")


def synthetic_profile(
    *,
    name: str,
    n_layers: int,
    total_bytes: int,
    expert_bytes: int = 0,
    n_embd: int,
    n_heads: int,
    n_kv_heads: int | None = None,
    head_dim: int | None = None,
    context_length: int | None = None,
    expert_count: int = 0,
    expert_used_count: int = 0,
) -> ModelProfile:
    """Evenly split a total size when no GGUF tensors are available.

    About 2% of the dense bytes are treated as the CPU-side token embedding
    and about 1% as the output layer, matching the split llama.cpp actually
    offloads. A real `--model` file replaces this approximation.
    """

    if n_layers < 1:
        raise FitVramError("--layers must be >= 1")
    if total_bytes <= 0:
        raise FitVramError("model size must be positive")
    if expert_bytes < 0 or expert_bytes > total_bytes:
        raise FitVramError("--expert-gib must be between 0 and the model size")
    if n_heads < 1 or n_embd < 1:
        raise FitVramError("--embd and --heads must be positive")
    kv_heads = n_heads if n_kv_heads is None else n_kv_heads
    if head_dim is None:
        if n_embd % n_heads != 0:
            raise FitVramError(
                f"embedding length {n_embd} is not divisible by head count {n_heads}; pass --head-dim"
            )
        head_dim = n_embd // n_heads
    if expert_bytes > 0 and expert_count <= 0:
        expert_count = 1
        if expert_used_count <= 0:
            expert_used_count = 1

    dense_total = total_bytes - expert_bytes
    input_bytes = dense_total // 50
    output_bytes = dense_total // 100
    repeating = dense_total - input_bytes - output_bytes
    layer_dense, dense_rem = divmod(repeating, n_layers)
    layer_expert, expert_rem = divmod(expert_bytes, n_layers)
    layers = [
        LayerWeights(dense_bytes=layer_dense, expert_bytes=layer_expert) for _ in range(n_layers)
    ]
    layers[-1].dense_bytes += dense_rem
    layers[-1].expert_bytes += expert_rem
    profile = ModelProfile(
        name=name,
        architecture="synthetic",
        n_layers=n_layers,
        n_embd=n_embd,
        n_heads=n_heads,
        n_kv_heads=kv_heads,
        head_dim=head_dim,
        layers=layers,
        context_length=context_length,
        expert_count=expert_count,
        expert_used_count=expert_used_count,
        input_dense_bytes=input_bytes,
        output_dense_bytes=output_bytes,
        source="synthetic",
        notes=[
            "这些大小是按 --model-gib 均匀拆开的近似值。指向真实 GGUF 时会按每个张量计算。"
        ],
    )
    validate_profile(profile)
    return profile
