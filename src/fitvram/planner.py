"""Choose how many llama.cpp layers go to the GPU, and what happens to the rest.

The placement rules follow current llama.cpp (the pinned Windows build):

* `-ngl N` is a count of device slots. One slot is the output layer. The
  others are the last repeating blocks. `N = n_layers + 1` (the CLI value
  `all`) puts every repeating block and the output layer on the GPU.
* The token embedding stays on the CPU even at full offload.
* `--cpu-moe` keeps `ffn_*_exps` tensors on the CPU. Those bytes are then
  memory-mapped: Windows keeps the hot pages in RAM and reads the rest from
  the GGUF file on disk.
* KV cache is not in the GGUF file. KV for GPU layers is charged to VRAM
  (unless `--no-kv-offload`). KV for CPU layers is charged to RAM. It cannot
  spill to SSD the way weights can.

The VRAM reserve is slack for the CUDA context, the compute buffer, and
fragmentation. It is not a measured graph size.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from fitvram.errors import FitVramError
from fitvram.hardware import Machine
from fitvram.profile import ModelProfile, validate_profile
from fitvram.sizes import GIB, MIB, kv_bytes_per_token, kv_needs_flash_attn

_CONTEXT_STEPS = (65536, 32768, 16384, 8192, 4096, 2048, 1024, 512)


@dataclass(frozen=True)
class GpuAssignment:
    repeating: frozenset[int]
    output_on_gpu: bool

    @property
    def n_repeating(self) -> int:
        return len(self.repeating)


def gpu_assignment(n_layers: int, n_gpu_layers: int) -> GpuAssignment:
    """Mirror llama.cpp `i_gpu_start` / `act_gpu_layers` in llama-model.cpp."""

    if n_layers < 1:
        raise FitVramError("n_layers must be >= 1")
    if n_gpu_layers <= 0:
        return GpuAssignment(frozenset(), False)
    act = min(n_gpu_layers, n_layers + 1)
    start = max(n_layers + 1 - n_gpu_layers, 0)
    repeating = frozenset(
        il for il in range(n_layers) if il >= start and (il - start) < act
    )
    output_on_gpu = n_layers >= start and (n_layers - start) < act
    return GpuAssignment(repeating, output_on_gpu)


@dataclass
class PlanOptions:
    context: int = 4096
    cache_type_k: str = "f16"
    cache_type_v: str = "f16"
    vram_reserve_mib: int | None = None
    ram_reserve_mib: int | None = None
    n_gpu_layers: int | None = None
    cpu_moe: bool | None = None
    moe_cache_mib: int | None = None
    mlock: bool = False
    load_mode: str | None = None
    allow_shrink_ctx: bool = True
    allow_over_context: bool = False
    kv_offload: bool = True
    parallel: int = 1
    batch_size: int | None = None
    ubatch_size: int | None = None
    upstream_fit: bool = False


@dataclass(frozen=True)
class Notice:
    level: str
    code: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"level": self.level, "code": self.code, "message": self.message}


@dataclass
class Plan:
    tier: str
    within_budget: bool
    n_layers: int
    n_gpu_layers: int
    n_gpu_layers_arg: str
    repeating_layers_on_gpu: int
    output_on_gpu: bool
    context_length: int
    context_requested: int
    model_context_length: int | None
    load_mode: str
    cpu_moe: bool
    moe_cache_mib: int
    cache_type_k: str
    cache_type_v: str
    flash_attn: str | None
    kv_offload: bool
    batch_size: int
    ubatch_size: int
    parallel: int
    upstream_fit: bool
    vram_reserve_bytes: int
    vram_budget_bytes: int
    vram_weight_bytes: int
    vram_kv_bytes: int
    ram_budget_bytes: int
    ram_weight_bytes: int
    ram_kv_bytes: int
    weight_spill_bytes: int
    active_weight_spill_bytes: int
    gpu_name: str | None
    model_name: str
    architecture: str
    weight_bytes: int
    input_bytes: int
    notices: list[Notice] = field(default_factory=list)

    @property
    def vram_moe_cache_bytes(self) -> int:
        return self.moe_cache_mib * MIB

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["notices"] = [notice.to_dict() for notice in self.notices]
        data["vram_moe_cache_bytes"] = self.vram_moe_cache_bytes
        return data


@dataclass
class _Placement:
    n_gpu_layers: int
    cpu_moe: bool
    context: int
    gpu_dense: int
    gpu_expert: int
    cpu_dense: int
    cpu_expert: int
    kv_vram: int
    kv_ram: int
    repeating_gpu: int
    output_on_gpu: bool
    within_budget: bool
    overflow: int
    weight_spill: int
    active_spill: int

    @property
    def gpu_weights(self) -> int:
        return self.gpu_dense + self.gpu_expert

    @property
    def cpu_weights(self) -> int:
        return self.cpu_dense + self.cpu_expert

    def score(self) -> tuple[int, int, int, int]:
        return (
            self.active_spill,
            -self.gpu_dense,
            -(self.gpu_dense + self.gpu_expert),
            1 if self.cpu_moe else 0,
        )


def default_vram_reserve_bytes(pool_bytes: int) -> int:
    """10% of the VRAM pool, clamped to 512–1536 MiB and at most half the pool."""

    if pool_bytes <= 0:
        return 0
    raw = pool_bytes // 10
    reserve = max(512 * MIB, min(1536 * MIB, raw))
    return min(reserve, pool_bytes // 2)


def ram_budget_bytes(machine: Machine, reserve_mib: int | None) -> int:
    available = machine.ram_available_bytes
    total = machine.ram_total_bytes
    if reserve_mib is not None:
        if reserve_mib < 0:
            raise FitVramError("--ram-reserve-mib cannot be negative")
        base = total if available is None else available
        return max(0, base - reserve_mib * MIB)
    if available is not None:
        reserve = max(GIB, (available * 8) // 100)
        return max(0, available - reserve)
    reserve = max(2 * GIB, (total * 20) // 100)
    return max(0, total - reserve)


def vram_budget_bytes(machine: Machine, reserve_mib: int | None) -> tuple[int, int]:
    """Return (budget_bytes, reserve_bytes)."""

    if machine.vram_free_bytes is None:
        pool = machine.vram_total_bytes
    else:
        pool = min(machine.vram_free_bytes, machine.vram_total_bytes)
    if reserve_mib is None:
        reserve = default_vram_reserve_bytes(pool)
    else:
        if reserve_mib < 0:
            raise FitVramError("--vram-reserve-mib cannot be negative")
        reserve = reserve_mib * MIB
    return max(0, pool - reserve), reserve


def default_batch_sizes(vram_budget: int) -> tuple[int, int]:
    if vram_budget < 6 * GIB:
        return 256, 128
    if vram_budget < 10 * GIB:
        return 512, 256
    return 2048, 512


def context_ladder(requested: int, allow_shrink: bool) -> list[int]:
    if requested < 1:
        raise FitVramError("--ctx must be >= 1")
    if not allow_shrink:
        return [requested]
    ladder = [requested]
    for step in _CONTEXT_STEPS:
        if step < requested:
            ladder.append(step)
    return ladder


def _scale_experts(expert_bytes: int, used: int, count: int) -> int:
    if expert_bytes <= 0:
        return 0
    if count <= 0 or used <= 0:
        return expert_bytes
    used = min(used, count)
    return (expert_bytes * used) // count


def _place(
    profile: ModelProfile, n_gpu_layers: int, cpu_moe: bool
) -> tuple[int, int, int, int, GpuAssignment]:
    assignment = gpu_assignment(profile.n_layers, n_gpu_layers)
    gpu_dense = gpu_expert = cpu_dense = cpu_expert = 0

    def add(on_gpu: bool, dense: int, expert: int) -> None:
        nonlocal gpu_dense, gpu_expert, cpu_dense, cpu_expert
        if on_gpu:
            gpu_dense += dense
            if cpu_moe:
                cpu_expert += expert
            else:
                gpu_expert += expert
        else:
            cpu_dense += dense
            cpu_expert += expert

    for index, layer in enumerate(profile.layers):
        add(index in assignment.repeating, layer.dense_bytes, layer.expert_bytes)
    add(assignment.output_on_gpu, profile.output_dense_bytes, profile.output_expert_bytes)
    add(False, profile.input_dense_bytes, profile.input_expert_bytes)
    add(False, profile.other_dense_bytes, profile.other_expert_bytes)
    return gpu_dense, gpu_expert, cpu_dense, cpu_expert, assignment


def _evaluate(
    profile: ModelProfile,
    *,
    n_gpu_layers: int,
    cpu_moe: bool,
    context: int,
    parallel: int,
    cache_k: str,
    cache_v: str,
    kv_offload: bool,
    vram_budget: int,
    ram_budget: int,
    moe_cache_bytes: int,
) -> _Placement:
    gpu_dense, gpu_expert, cpu_dense, cpu_expert, assignment = _place(
        profile, n_gpu_layers, cpu_moe
    )
    per_layer = _layer_kv_bytes(profile, context, parallel, cache_k, cache_v)
    repeating_gpu = assignment.n_repeating
    if kv_offload:
        kv_vram = repeating_gpu * per_layer
        kv_ram = (profile.n_layers - repeating_gpu) * per_layer
    else:
        kv_vram = 0
        kv_ram = profile.n_layers * per_layer
    extra = moe_cache_bytes if cpu_moe and moe_cache_bytes else 0
    vram_over = max(0, gpu_dense + gpu_expert + kv_vram + extra - vram_budget)
    # A zero budget cannot host a CUDA context, even if the chosen slot is empty.
    if vram_budget <= 0 and n_gpu_layers > 0:
        vram_over = max(vram_over, 1)
    kv_over = max(0, kv_ram - ram_budget)
    weight_room = max(0, ram_budget - kv_ram)
    cpu_weights = cpu_dense + cpu_expert
    weight_spill = max(0, cpu_weights - weight_room)
    effective = cpu_dense + _scale_experts(
        cpu_expert, profile.expert_used_count, profile.expert_count
    )
    active_spill = max(0, effective - weight_room)
    return _Placement(
        n_gpu_layers=n_gpu_layers,
        cpu_moe=cpu_moe,
        context=context,
        gpu_dense=gpu_dense,
        gpu_expert=gpu_expert,
        cpu_dense=cpu_dense,
        cpu_expert=cpu_expert,
        kv_vram=kv_vram,
        kv_ram=kv_ram,
        repeating_gpu=repeating_gpu,
        output_on_gpu=assignment.output_on_gpu,
        within_budget=vram_over == 0 and kv_over == 0,
        overflow=vram_over + kv_over,
        weight_spill=weight_spill,
        active_spill=active_spill,
    )


def _layer_kv_bytes(
    profile: ModelProfile, context: int, parallel: int, cache_k: str, cache_v: str
) -> int:
    key = kv_bytes_per_token(profile.n_kv_heads * profile.head_dim, cache_k)
    value = kv_bytes_per_token(profile.n_kv_heads * profile.value_head_dim, cache_v)
    return context * parallel * (key + value)


def _modes(profile: ModelProfile, choice: bool | None) -> tuple[list[bool], bool]:
    ignored = False
    if choice is True:
        if profile.has_experts():
            return [True], False
        return [False], True
    if choice is False:
        return [False], False
    modes = [False]
    if profile.has_experts():
        modes.append(True)
    return modes, ignored


def _ngl_values(profile: ModelProfile, forced: int | None) -> list[int]:
    if forced is None:
        return list(range(profile.n_layers + 1, -1, -1))
    return [max(0, forced)]


def plan(profile: ModelProfile, machine: Machine, options: PlanOptions | None = None) -> Plan:
    validate_profile(profile)
    options = options or PlanOptions()
    if options.parallel < 1:
        raise FitVramError("--parallel must be >= 1")
    if options.context < 1:
        raise FitVramError("--ctx must be >= 1")
    if options.batch_size is not None and options.batch_size < 1:
        raise FitVramError("--batch must be >= 1")
    if options.ubatch_size is not None and options.ubatch_size < 1:
        raise FitVramError("--ubatch must be >= 1")
    if options.load_mode is not None and options.load_mode not in {
        "auto",
        "none",
        "mmap",
        "mlock",
        "mmap+mlock",
        "dio",
    }:
        raise FitVramError(
            "--load-mode must be auto, none, mmap, mlock, mmap+mlock, or dio"
        )
    if options.moe_cache_mib is not None and options.moe_cache_mib < 0:
        raise FitVramError("--moe-cache-mib cannot be negative")

    vram_budget, vram_reserve = vram_budget_bytes(machine, options.vram_reserve_mib)
    ram_budget = ram_budget_bytes(machine, options.ram_reserve_mib)
    modes, cpu_moe_ignored = _modes(profile, options.cpu_moe)
    forced_ngl = options.n_gpu_layers
    if forced_ngl is not None and forced_ngl < 0:
        raise FitVramError("--n-gpu-layers cannot be negative")
    # Values above the upstream maximum do not move any more tensors.
    if forced_ngl is not None:
        forced_ngl = min(forced_ngl, profile.n_layers + 1)

    requested = options.context
    capped = False
    if (
        profile.context_length
        and not options.allow_over_context
        and requested > profile.context_length
    ):
        requested = profile.context_length
        capped = True

    user_cache = 0
    if options.moe_cache_mib:
        user_cache = options.moe_cache_mib * MIB

    ladder = context_ladder(requested, options.allow_shrink_ctx)
    chosen: _Placement | None = None
    shrunk = False
    for index, ctx in enumerate(ladder):
        fitting = [
            item
            for item in _candidates(
                profile,
                options,
                ctx,
                modes,
                forced_ngl,
                vram_budget,
                ram_budget,
                user_cache,
            )
            if item.within_budget
        ]
        if fitting:
            chosen = min(fitting, key=lambda item: item.score())
            shrunk = index > 0
            break

    unfittable = chosen is None
    if chosen is None:
        failures = _candidates(
            profile,
            options,
            requested,
            modes,
            forced_ngl,
            vram_budget,
            ram_budget,
            user_cache,
        )
        chosen = min(failures, key=lambda item: (item.overflow, item.score()))

    return _assemble(
        profile,
        machine,
        options,
        chosen,
        vram_budget=vram_budget,
        vram_reserve=vram_reserve,
        ram_budget=ram_budget,
        requested_context=options.context,
        capped=capped,
        shrunk=shrunk,
        unfittable=unfittable,
        tried_contexts=ladder,
        cpu_moe_ignored=cpu_moe_ignored,
        forced=options.n_gpu_layers is not None,
    )


def _candidates(
    profile: ModelProfile,
    options: PlanOptions,
    context: int,
    modes: list[bool],
    forced_ngl: int | None,
    vram_budget: int,
    ram_budget: int,
    user_cache: int,
) -> list[_Placement]:
    found: list[_Placement] = []
    for cpu_moe in modes:
        for n_gpu in _ngl_values(profile, forced_ngl):
            found.append(
                _evaluate(
                    profile,
                    n_gpu_layers=n_gpu,
                    cpu_moe=cpu_moe,
                    context=context,
                    parallel=options.parallel,
                    cache_k=options.cache_type_k,
                    cache_v=options.cache_type_v,
                    kv_offload=options.kv_offload,
                    vram_budget=vram_budget,
                    ram_budget=ram_budget,
                    moe_cache_bytes=user_cache,
                )
            )
    return found


def _assemble(
    profile: ModelProfile,
    machine: Machine,
    options: PlanOptions,
    chosen: _Placement,
    *,
    vram_budget: int,
    vram_reserve: int,
    ram_budget: int,
    requested_context: int,
    capped: bool,
    shrunk: bool,
    unfittable: bool,
    tried_contexts: list[int],
    cpu_moe_ignored: bool,
    forced: bool,
) -> Plan:
    notices: list[Notice] = []
    full_offload = chosen.n_gpu_layers >= profile.n_layers + 1
    if unfittable and forced:
        tier = "over-budget"
    elif unfittable:
        tier = "unfittable"
    elif forced and not chosen.within_budget:
        tier = "over-budget"
    elif chosen.weight_spill > 0 and chosen.gpu_weights == 0 and chosen.kv_vram == 0:
        tier = "ram+ssd"
    elif chosen.gpu_weights == 0 and chosen.kv_vram == 0:
        tier = "ram"
    elif chosen.weight_spill > 0:
        tier = "vram+ram+ssd"
    elif full_offload:
        tier = "gpu"
    else:
        tier = "vram+ram"

    moe_cache_mib = 0
    if chosen.cpu_moe:
        if options.moe_cache_mib is not None:
            moe_cache_mib = options.moe_cache_mib
        elif chosen.within_budget and not options.upstream_fit:
            leftover = vram_budget - chosen.gpu_weights - chosen.kv_vram
            if leftover >= 768 * MIB:
                moe_cache_mib = min(2048, (leftover // 2) // MIB)
    elif options.moe_cache_mib not in (None, 0):
        notices.append(
            Notice(
                "warning",
                "moe-cache-unused",
                "忽略了 --moe-cache-mib：当前方案没有把专家权重留在 CPU 上，GPU 专家缓存不会生效。",
            )
        )

    load_mode, load_notices = _load_mode(options, chosen)
    notices.extend(load_notices)

    if options.batch_size is None or options.ubatch_size is None:
        auto_batch, auto_ubatch = default_batch_sizes(vram_budget)
    else:
        auto_batch, auto_ubatch = options.batch_size, options.ubatch_size
    batch = options.batch_size if options.batch_size is not None else auto_batch
    ubatch = options.ubatch_size if options.ubatch_size is not None else auto_ubatch
    if (batch, ubatch) != (2048, 512):
        notices.append(
            Notice(
                "note",
                "batch-reduced",
                f"显存预算不高，逻辑 batch 设为 {batch}，物理 ubatch 设为 {ubatch}，"
                "用来压低 llama.cpp 的临时计算缓冲。需要吞吐时再自行加大。",
            )
        )

    flash = None
    if kv_needs_flash_attn(options.cache_type_k) or kv_needs_flash_attn(options.cache_type_v):
        flash = "on"
        notices.append(
            Notice(
                "note",
                "flash-attn",
                "KV cache 不是 f16/bf16/f32，启动参数里会加上 -fa on。量化 KV 依赖 llama.cpp 的 Flash Attention。",
            )
        )

    ngl_arg = "auto" if options.upstream_fit else (
        "all" if chosen.n_gpu_layers >= profile.n_layers + 1 else str(chosen.n_gpu_layers)
    )

    notices.append(
        Notice(
            "note",
            "estimate",
            "显存和内存占用是估算。预留空间用来覆盖 CUDA 上下文、计算缓冲和碎片，不是 llama.cpp 图的实测值。"
            "如果仍然报显存不足，把 --vram-reserve-mib 调大，或降低 --ctx。",
        )
    )
    if profile.sliding_window:
        notices.append(
            Notice(
                "note",
                "sliding-window",
                f"模型元数据里有滑动窗口 {profile.sliding_window}。本工具仍按完整上下文估算 KV，"
                "实际占用可能更小。",
            )
        )
    expert_bytes = chosen.cpu_expert + chosen.gpu_expert
    if expert_bytes > 0 and (profile.expert_count <= 0 or profile.expert_used_count <= 0):
        notices.append(
            Notice(
                "note",
                "expert-activity-unknown",
                "找到了专家张量，但没有 expert_count / expert_used_count。活跃专家按 100% 估算，偏保守。",
            )
        )
    if chosen.cpu_moe:
        notices.append(
            Notice(
                "note",
                "cpu-moe",
                "专家权重（ffn_*_exps）留在 CPU，通过 --cpu-moe 交给 llama.cpp。"
                "注意力等稠密层仍可进显存。每个 token 只碰到一小部分专家，所以固态压力通常小于专家总体积。",
            )
        )
    if cpu_moe_ignored:
        notices.append(
            Notice(
                "note",
                "cpu-moe-ignored",
                "模型里没有 MoE 专家张量，已忽略 --cpu-moe。",
            )
        )
    input_bytes = profile.input_dense_bytes + profile.input_expert_bytes
    if input_bytes > 0 and full_offload and chosen.within_budget:
        notices.append(
            Notice(
                "note",
                "input-on-cpu",
                "即使 -ngl all，llama.cpp 也把 token embedding（输入层）留在 CPU。"
                "这部分走内存映射，不占显存。",
            )
        )
    if chosen.weight_spill > 0 and chosen.within_budget:
        notices.append(
            Notice(
                "warning",
                "ssd-spill",
                "放不进显存的权重也放不进内存预算。多出来的 "
                f"{_fmt(chosen.weight_spill)} 会通过内存映射从 GGUF 所在的磁盘按页读取。"
                "请把文件放在本地固态硬盘上，不要放在机械盘、网络盘或 OneDrive 占位文件里。",
            )
        )
    if capped:
        notices.append(
            Notice(
                "warning",
                "context-capped",
                f"请求的上下文 {requested_context} 超过模型元数据里的 {profile.context_length}，"
                "已降到模型上下文。若确实要外推，加 --allow-over-context。",
            )
        )
    if shrunk:
        notices.append(
            Notice(
                "warning",
                "context-shrunk",
                f"上下文从 {requested_context} 降到 {chosen.context}，否则 KV cache 放不进显存或内存。"
                "KV 不在 GGUF 里，不能像权重那样从固态分页。可用 --no-shrink-ctx 禁止自动降低，"
                "或改用 --cache-type-k q8_0 --cache-type-v q8_0。",
            )
        )
    if machine.gpu_count > 1:
        notices.append(
            Notice(
                "note",
                "single-gpu-budget",
                f"检测到 {machine.gpu_count} 块 GPU。方案只使用空闲显存最大的一块"
                f"（{machine.gpu_name or '未知'}）。多卡拆分需要你自己设置 CUDA_VISIBLE_DEVICES 或 llama.cpp 的 -sm。",
            )
        )
    if unfittable and not forced:
        notices.append(
            Notice(
                "warning",
                "unfittable",
                _unfittable_message(chosen, vram_budget, ram_budget, tried_contexts),
            )
        )
    elif forced and not chosen.within_budget:
        if chosen.gpu_weights + chosen.kv_vram > vram_budget:
            notices.append(
                Notice(
                    "warning",
                    "vram-over-budget",
                    "指定的 -ngl 使估算的显存占用超过预算。默认不会启动。确认后可加 --force。",
                )
            )
        if chosen.kv_ram > ram_budget:
            notices.append(
                Notice(
                    "warning",
                    "kv-ram-over-budget",
                    "CPU 侧 KV cache 超过内存预算。KV 不能从模型文件分页。默认不会启动。可加 --force。",
                )
            )
    if options.upstream_fit and chosen.within_budget:
        notices.append(
            Notice(
                "note",
                "upstream-fit",
                "启动参数使用 -ngl auto 和 --fit on，让 llama.cpp 自己决定放进显存的层数。"
                "内存还是固态仍由本工具选择的 --load-mode 决定。",
            )
        )
    for text in profile.notes:
        notices.append(Notice("note", "profile", text))

    return Plan(
        tier=tier,
        within_budget=chosen.within_budget and not unfittable,
        n_layers=profile.n_layers,
        n_gpu_layers=chosen.n_gpu_layers,
        n_gpu_layers_arg=ngl_arg,
        repeating_layers_on_gpu=chosen.repeating_gpu,
        output_on_gpu=chosen.output_on_gpu,
        context_length=chosen.context,
        context_requested=requested_context,
        model_context_length=profile.context_length,
        load_mode=load_mode,
        cpu_moe=chosen.cpu_moe,
        moe_cache_mib=moe_cache_mib,
        cache_type_k=options.cache_type_k,
        cache_type_v=options.cache_type_v,
        flash_attn=flash,
        kv_offload=options.kv_offload,
        batch_size=batch,
        ubatch_size=ubatch,
        parallel=options.parallel,
        upstream_fit=options.upstream_fit,
        vram_reserve_bytes=vram_reserve,
        vram_budget_bytes=vram_budget,
        vram_weight_bytes=chosen.gpu_weights,
        vram_kv_bytes=chosen.kv_vram,
        ram_budget_bytes=ram_budget,
        ram_weight_bytes=chosen.cpu_weights,
        ram_kv_bytes=chosen.kv_ram,
        weight_spill_bytes=chosen.weight_spill,
        active_weight_spill_bytes=chosen.active_spill,
        gpu_name=machine.gpu_name,
        model_name=profile.name,
        architecture=profile.architecture,
        weight_bytes=profile.weight_bytes(),
        input_bytes=profile.input_dense_bytes + profile.input_expert_bytes,
        notices=notices,
    )


def _load_mode(options: PlanOptions, chosen: _Placement) -> tuple[str, list[Notice]]:
    notices: list[Notice] = []
    if options.load_mode:
        mode = options.load_mode
        if mode == "none":
            code = "load-mode-none-overflow" if chosen.weight_spill > 0 else "load-mode-none"
            level = "warning" if chosen.weight_spill > 0 else "note"
            notices.append(
                Notice(
                    level,
                    code,
                    "load-mode none 会把权重复制进普通内存，不再用 GGUF 文件给缺页托底。"
                    + (
                        " CPU 侧权重大于内存预算，这样加载很容易失败。"
                        if chosen.weight_spill > 0
                        else ""
                    ),
                )
            )
        elif mode == "dio":
            notices.append(
                Notice(
                    "note",
                    "load-mode-dio",
                    "DirectIO 绕过系统缓存，缺页直接打到磁盘。只有你明确想绕开页面缓存时才用。",
                )
            )
        elif mode in {"mlock", "mmap+mlock"} and chosen.weight_spill > 0:
            notices.append(
                Notice(
                    "warning",
                    "mlock-oversize",
                    "CPU 侧权重放不进内存预算，仍然按你指定的 load-mode 锁定。"
                    "Windows 上锁页可能失败，也可能把其他程序挤出去。",
                )
            )
        return mode, notices

    if options.mlock:
        if chosen.cpu_weights == 0:
            notices.append(
                Notice(
                    "note",
                    "mlock-unused",
                    "没有留在 CPU 上的权重，不加 mlock。",
                )
            )
            return "mmap", notices
        if chosen.weight_spill > 0:
            notices.append(
                Notice(
                    "warning",
                    "mlock-skipped",
                    "CPU 侧权重放不进内存预算，已改为 --load-mode mmap，而不是把超出的部分锁进内存。",
                )
            )
            return "mmap", notices
        notices.append(
            Notice(
                "note",
                "windows-mlock",
                "将使用 --load-mode mmap+mlock。Windows 的锁页受工作集上限影响，llama.cpp 锁不住时会退回普通映射。",
            )
        )
        return "mmap+mlock", notices
    return "mmap", notices


def _unfittable_message(
    chosen: _Placement, vram_budget: int, ram_budget: int, tried: list[int]
) -> str:
    parts = [
        "没有找到放得下的组合。",
        f"显存预算 {_fmt(vram_budget)}，内存预算 {_fmt(ram_budget)}。",
    ]
    if chosen.kv_ram > ram_budget:
        parts.append(
            f"CPU 侧 KV 约 {_fmt(chosen.kv_ram)}，已经超过内存预算。KV cache 不能从 GGUF 分页。"
        )
    if chosen.gpu_weights + chosen.kv_vram > vram_budget:
        parts.append(
            f"放到 GPU 的权重加 KV 约 {_fmt(chosen.gpu_weights + chosen.kv_vram)}，超过显存预算。"
        )
    if len(tried) > 1:
        parts.append(
            f"已尝试把上下文降到 {tried[-1]}，仍然不够。可以改用更小的 KV 类型，例如 "
            "--cache-type-k q8_0 --cache-type-v q8_0，或 --cache-type-k q4_0 --cache-type-v q4_0。"
        )
    else:
        parts.append("本次没有自动缩小上下文（--no-shrink-ctx）。")
    return "".join(parts)


def _fmt(n: int) -> str:
    if abs(n) >= GIB:
        return f"{n / GIB:.2f} GiB"
    return f"{n / MIB:.1f} MiB"
