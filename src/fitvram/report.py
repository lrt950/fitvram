"""Chinese text report for a plan. JSON output is produced separately."""

from __future__ import annotations

from fitvram.hardware import Machine
from fitvram.planner import Plan
from fitvram.sizes import GIB, MIB

_TIER = {
    "gpu": "可卸载层都在显存里（token embedding 仍在内存，这是 llama.cpp 的固定行为）",
    "vram+ram": "一部分权重在显存，其余预计能留在内存里",
    "vram+ram+ssd": "显存放不下的权重也超过内存预算，多出的部分从固态上的 GGUF 按页读取",
    "ram": "没有把层放进显存，权重预计能留在内存里",
    "ram+ssd": "没有把层放进显存，权重超过内存预算，需要从固态分页",
    "unfittable": "按当前上下文放不下（通常是 KV cache，KV 不能从模型文件分页）",
    "over-budget": "指定的 -ngl 超出估算预算",
}


def format_bytes(n: int) -> str:
    if abs(n) >= GIB:
        return f"{n / GIB:.2f} GiB"
    return f"{n / MIB:.1f} MiB"


def render_machine(machine: Machine) -> str:
    lines = [
        "fitvram 硬件",
        f"  系统: RAM {format_bytes(machine.ram_total_bytes)}"
        + (
            f"，可用 {format_bytes(machine.ram_available_bytes)}"
            if machine.ram_available_bytes is not None
            else ""
        ),
        f"  nvidia-smi: {machine.nvidia_smi}",
    ]
    if not machine.gpus:
        lines.append("  GPU: 未检测到 NVIDIA 设备")
    else:
        for index, gpu in enumerate(machine.gpus):
            mark = "（用于规划）" if gpu.name == machine.gpu_name and index == _primary_index(machine) else ""
            lines.append(
                f"  GPU{index}: {gpu.name}  总显存 {format_bytes(gpu.vram_total_bytes)}"
                f"  空闲 {format_bytes(gpu.vram_free_bytes)}  驱动 {gpu.driver_version}{mark}"
            )
    if machine.cuda_version:
        lines.append(f"  驱动支持的最高 CUDA: {machine.cuda_version}")
    return "\n".join(lines)


def _primary_index(machine: Machine) -> int:
    if not machine.gpus:
        return -1
    best = max(
        range(len(machine.gpus)),
        key=lambda index: (
            machine.gpus[index].vram_free_bytes,
            machine.gpus[index].vram_total_bytes,
        ),
    )
    return best


def render_plan(plan: Plan, command_line: str | None = None) -> str:
    lines = [
        f"fitvram 卸载方案  tier={plan.tier}",
        f"  {_TIER.get(plan.tier, plan.tier)}",
        f"  模型: {plan.model_name or '(未命名)'}  架构 {plan.architecture}  "
        f"{plan.n_layers} 层  权重 {format_bytes(plan.weight_bytes)}",
    ]
    if plan.gpu_name:
        lines.append(f"  GPU: {plan.gpu_name}")
    lines.extend(
        [
            f"  显存预算: {format_bytes(plan.vram_budget_bytes)}"
            f"（预留 {format_bytes(plan.vram_reserve_bytes)}）",
            f"  显存占用估算: 权重 {format_bytes(plan.vram_weight_bytes)}"
            f" + KV {format_bytes(plan.vram_kv_bytes)}"
            + (
                f" + MoE 缓存 {format_bytes(plan.vram_moe_cache_bytes)}"
                if plan.moe_cache_mib
                else ""
            ),
            f"  内存预算: {format_bytes(plan.ram_budget_bytes)}",
            f"  内存占用估算: CPU 权重 {format_bytes(plan.ram_weight_bytes)}"
            f" + CPU KV {format_bytes(plan.ram_kv_bytes)}",
            f"  固态分页: {format_bytes(plan.weight_spill_bytes)}"
            + (
                f"（按活跃专家估算约 {format_bytes(plan.active_weight_spill_bytes)}）"
                if plan.active_weight_spill_bytes != plan.weight_spill_bytes
                else ""
            ),
            f"  上下文: {plan.context_length}"
            + (
                f"（请求 {plan.context_requested}）"
                if plan.context_length != plan.context_requested
                else ""
            ),
            "  llama.cpp: "
            f"-ngl {plan.n_gpu_layers_arg}"
            f"（重复层 {plan.repeating_layers_on_gpu}/{plan.n_layers} 在显存，"
            f"输出层 {'在' if plan.output_on_gpu else '不在'}显存）"
            f"  --load-mode {plan.load_mode}"
            + ("  --cpu-moe" if plan.cpu_moe else ""),
        ]
    )
    if plan.notices:
        lines.append("  说明:")
        for notice in plan.notices:
            label = "注意" if notice.level == "warning" else "备注"
            lines.append(f"    [{label}] {notice.code}: {notice.message}")
    if command_line:
        lines.append("  命令:")
        lines.append(f"    {command_line}")
    return "\n".join(lines)
