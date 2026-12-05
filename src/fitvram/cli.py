"""Command line: detect, plan, and launch."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from fitvram import __version__
from fitvram.command import build_args, format_command
from fitvram.errors import FitVramError
from fitvram.gguf_meta import read_gguf
from fitvram.hardware import detect_machine, machine_from_overrides
from fitvram.planner import PlanOptions, plan
from fitvram.profile import ModelProfile, synthetic_profile
from fitvram.report import render_machine, render_plan
from fitvram.sizes import GIB

_LOAD_MODES = ("auto", "none", "mmap", "mlock", "mmap+mlock", "dio")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except FitVramError as exc:
        print(f"fitvram: {exc}", file=sys.stderr)
        return 1
    except BrokenPipeError:
        return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fitvram",
        description=(
            "Plan GPU / RAM / SSD offload for a GGUF model and launch llama.cpp on Windows. "
            "为 GGUF 规划显存、内存和固态卸载，并启动 llama.cpp。"
        ),
    )
    parser.add_argument("--version", action="version", version=f"fitvram {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    detect = sub.add_parser("detect", help="print GPU VRAM and system RAM")
    detect.add_argument("--json", action="store_true")
    detect.set_defaults(func=cmd_detect)

    plan_parser = sub.add_parser("plan", help="print an offload plan and do not launch")
    _add_shared(plan_parser)
    plan_parser.add_argument("--json", action="store_true")
    plan_parser.set_defaults(func=cmd_plan)

    run = sub.add_parser("run", help="plan, then start llama-cli or llama-server")
    _add_shared(run)
    run.add_argument("--json", action="store_true")
    run.add_argument("--dry-run", action="store_true", help="print the command and do not start it")
    run.add_argument("--force", action="store_true", help="launch even when the plan is over budget")
    run.add_argument("--server", action="store_true", help="launch llama-server instead of llama-cli")
    run.add_argument("--host", default="127.0.0.1")
    run.add_argument("--port", type=int, default=8080)
    run.add_argument("--llama-bin", help="path to llama-cli.exe or llama-server.exe")
    run.add_argument(
        "extra",
        nargs=argparse.REMAINDER,
        help="extra llama.cpp arguments, after --",
    )
    run.set_defaults(func=cmd_run)
    return parser


def _add_shared(parser: argparse.ArgumentParser) -> None:
    model = parser.add_argument_group("model")
    model.add_argument("--model", help="path to a local .gguf file")
    model.add_argument("--model-gib", type=float, help="dry-run size in GiB when there is no file")
    model.add_argument("--expert-gib", type=float, default=0.0, help="part of --model-gib that is MoE experts")
    model.add_argument("--layers", type=int, help="repeating layer count for --model-gib")
    model.add_argument("--embd", type=int, help="embedding length for --model-gib")
    model.add_argument("--heads", type=int, help="attention head count for --model-gib")
    model.add_argument("--kv-heads", type=int, help="KV head count; default is --heads")
    model.add_argument("--head-dim", type=int)
    model.add_argument("--model-ctx", type=int, help="training context recorded for a synthetic model")
    model.add_argument("--experts", type=int, help="override expert_count")
    model.add_argument("--experts-used", type=int, help="override experts used per token")

    machine = parser.add_argument_group("machine")
    machine.add_argument("--vram-mib", type=int, help="GPU VRAM total, MiB (overrides nvidia-smi)")
    machine.add_argument("--vram-free-mib", type=int, help="unused VRAM, MiB")
    machine.add_argument("--ram-mib", type=int, help="system RAM total, MiB")
    machine.add_argument("--ram-free-mib", type=int, help="available RAM, MiB")
    machine.add_argument(
        "--vram-reserve-mib",
        type=int,
        help="MiB to leave unused on the GPU (default: 10%% of the pool, clamped to 512–1536)",
    )
    machine.add_argument(
        "--ram-reserve-mib",
        type=int,
        help="MiB of RAM to keep for the OS and other programs",
    )

    offload = parser.add_argument_group("offload")
    offload.add_argument("--ctx", type=int, default=4096)
    offload.add_argument("--no-shrink-ctx", action="store_true")
    offload.add_argument("--allow-over-context", action="store_true")
    offload.add_argument("--cache-type-k", default="f16")
    offload.add_argument("--cache-type-v", default="f16")
    offload.add_argument("--no-kv-offload", action="store_true")
    offload.add_argument("--parallel", type=int, default=1)
    offload.add_argument("--n-gpu-layers", help="exact llama.cpp -ngl value, or 'all'")
    offload.add_argument("--cpu-moe", action="store_true", help="force expert weights onto the CPU")
    offload.add_argument("--no-cpu-moe", action="store_true", help="do not move experts to the CPU")
    offload.add_argument("--moe-cache-mib", type=int)
    offload.add_argument("--no-moe-cache", action="store_true")
    offload.add_argument("--mlock", action="store_true", help="ask for --load-mode mmap+mlock when the CPU side fits in RAM")
    offload.add_argument("--load-mode", choices=_LOAD_MODES)
    offload.add_argument("--batch", type=int)
    offload.add_argument("--ubatch", type=int)
    offload.add_argument(
        "--upstream-fit",
        action="store_true",
        help="pass -ngl auto and --fit on; fitvram still chooses --load-mode",
    )


def cmd_detect(args: argparse.Namespace) -> int:
    machine = detect_machine()
    if args.json:
        payload = machine.to_dict()
        payload["platform"] = sys.platform
        _emit_json(payload)
    else:
        print(render_machine(machine))
    if machine.nvidia_smi != "ok" or machine.gpu_count < 1:
        return 1
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    profile = _profile(args)
    machine = _machine(args)
    options = _options(args)
    result = plan(profile, machine, options)
    _emit(args, result, _model_path(args), server=False, host="127.0.0.1", port=8080, extra=None, executable=None)
    return 0 if result.within_budget else 2


def cmd_run(args: argparse.Namespace) -> int:
    if args.cpu_moe and args.no_cpu_moe:
        raise FitVramError("只能指定 --cpu-moe 或 --no-cpu-moe 其中一个")
    profile = _profile(args)
    if args.model_gib is not None:
        raise FitVramError("run 需要真实的 --model 文件。--model-gib 只能用于 plan。")
    machine = _machine(args)
    options = _options(args)
    if args.force:
        options.force = True
    result = plan(profile, machine, options)
    executable = _find_llama(args.llama_bin, server=args.server)
    _emit(
        args,
        result,
        _model_path(args),
        server=args.server,
        host=args.host,
        port=args.port,
        extra=_extra(args.extra),
        executable=executable,
    )
    if not result.within_budget and not args.force:
        print("fitvram: 方案超出预算，没有启动。加 --force 可强行启动。", file=sys.stderr)
        return 2
    if args.dry_run:
        if executable is None:
            print(
                "fitvram: 还没有 llama.cpp 可执行文件。在 Windows 上先运行 scripts\\setup.ps1，"
                "或设置 --llama-bin。这次是 dry-run，所以没有把它当成错误。",
                file=sys.stderr,
            )
        return 0
    if executable is None:
        print(
            "fitvram: 找不到 llama-cli.exe / llama-server.exe。"
            "在 Windows 上运行 scripts\\setup.ps1，或传入 --llama-bin。",
            file=sys.stderr,
        )
        return 1
    argv = [executable, *build_args(
        result,
        _model_path(args),
        server=args.server,
        host=args.host,
        port=args.port,
        extra=_extra(args.extra),
    )]
    try:
        completed = subprocess.run(argv, check=False)
    except OSError as exc:
        print(f"fitvram: 无法启动 {executable}: {exc}", file=sys.stderr)
        return 1
    return completed.returncode


def _emit(args, result, model_path, *, server, host, port, extra, executable) -> None:
    llama_args = build_args(result, model_path, server=server, host=host, port=port, extra=extra)
    exe = executable or ("llama-server.exe" if server else "llama-cli.exe")
    command = format_command(exe, llama_args)
    if args.json:
        payload = result.to_dict()
        payload["llama_args"] = llama_args
        payload["executable"] = exe
        payload["command"] = command
        _emit_json(payload)
        return
    print(render_plan(result, command))


def _emit_json(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _profile(args: argparse.Namespace) -> ModelProfile:
    if args.cpu_moe and args.no_cpu_moe:
        raise FitVramError("只能指定 --cpu-moe 或 --no-cpu-moe 其中一个")
    if args.moe_cache_mib is not None and args.no_moe_cache:
        raise FitVramError("只能指定 --moe-cache-mib 或 --no-moe-cache 其中一个")
    if bool(args.model) == (args.model_gib is not None):
        raise FitVramError("请只提供 --model 或 --model-gib 其中一个")
    if args.model:
        path = Path(args.model)
        if not path.is_file():
            raise FitVramError(f"找不到模型文件: {path}")
        profile = read_gguf(path)
    else:
        if args.layers is None or args.embd is None or args.heads is None:
            raise FitVramError("--model-gib 需要同时提供 --layers、--embd 和 --heads")
        profile = synthetic_profile(
            name="synthetic",
            n_layers=args.layers,
            total_bytes=_gib(args.model_gib),
            expert_bytes=_gib(args.expert_gib),
            n_embd=args.embd,
            n_heads=args.heads,
            n_kv_heads=args.kv_heads,
            head_dim=args.head_dim,
            context_length=args.model_ctx,
            expert_count=args.experts or 0,
            expert_used_count=args.experts_used or 0,
        )
    if args.experts is not None:
        profile.expert_count = args.experts
    if args.experts_used is not None:
        profile.expert_used_count = args.experts_used
    return profile


def _machine(args: argparse.Namespace):
    detected = None
    if args.vram_mib is None or args.ram_mib is None:
        detected = detect_machine()
    return machine_from_overrides(
        vram_mib=args.vram_mib,
        vram_free_mib=args.vram_free_mib,
        ram_mib=args.ram_mib,
        ram_free_mib=args.ram_free_mib,
        detected=detected,
    )


def _options(args: argparse.Namespace) -> PlanOptions:
    if args.n_gpu_layers is None:
        n_gpu = None
    elif args.n_gpu_layers.lower() == "all":
        n_gpu = 10**9
    else:
        try:
            n_gpu = int(args.n_gpu_layers)
        except ValueError as exc:
            raise FitVramError("--n-gpu-layers 必须是整数或 all") from exc
    if args.no_moe_cache:
        moe_cache = 0
    else:
        moe_cache = args.moe_cache_mib
    cpu_moe: bool | None
    if args.cpu_moe:
        cpu_moe = True
    elif args.no_cpu_moe:
        cpu_moe = False
    else:
        cpu_moe = None
    return PlanOptions(
        context=args.ctx,
        cache_type_k=args.cache_type_k,
        cache_type_v=args.cache_type_v,
        vram_reserve_mib=args.vram_reserve_mib,
        ram_reserve_mib=args.ram_reserve_mib,
        n_gpu_layers=n_gpu,
        cpu_moe=cpu_moe,
        moe_cache_mib=moe_cache,
        mlock=args.mlock,
        load_mode=args.load_mode,
        allow_shrink_ctx=not args.no_shrink_ctx,
        allow_over_context=args.allow_over_context,
        kv_offload=not args.no_kv_offload,
        parallel=args.parallel,
        batch_size=args.batch,
        ubatch_size=args.ubatch,
        upstream_fit=args.upstream_fit,
    )


def _model_path(args: argparse.Namespace) -> str:
    if args.model:
        return str(Path(args.model))
    return "synthetic.gguf"


def _gib(value: float) -> int:
    if value < 0:
        raise FitVramError("sizes in GiB cannot be negative")
    return int(round(value * GIB))


def _extra(remainder: list[str] | None) -> list[str]:
    if not remainder:
        return []
    if remainder[0] == "--":
        return remainder[1:]
    return remainder


def _find_llama(explicit: str | None, *, server: bool) -> str | None:
    names = ("llama-server.exe", "llama-server") if server else ("llama-cli.exe", "llama-cli")
    if explicit:
        path = Path(explicit)
        if server and path.name.lower().startswith("llama-cli"):
            for name in names:
                sibling = path.with_name(name)
                if sibling.is_file():
                    return str(sibling)
        return str(path)
    env = os.environ.get("FITVRAM_LLAMA_BIN")
    if env and not server:
        return env
    if env and server:
        base = Path(env)
        for name in names:
            sibling = base.with_name(name)
            if sibling.is_file():
                return str(sibling)
    roots: list[Path] = []
    if os.environ.get("FITVRAM_ROOT"):
        roots.append(Path(os.environ["FITVRAM_ROOT"]))
    roots.append(Path(__file__).resolve().parents[2])
    roots.append(Path.cwd())
    seen: set[Path] = set()
    for root in roots:
        runtime = root / "runtime"
        try:
            key = runtime.resolve()
        except OSError:
            key = runtime
        if key in seen or not runtime.is_dir():
            continue
        seen.add(key)
        matches: list[Path] = []
        for name in names:
            matches.extend(runtime.rglob(name))
        if matches:
            matches.sort(key=lambda item: ("cuda" not in str(item).lower(), len(str(item))))
            return str(matches[0])
    for name in names:
        found = shutil.which(name)
        if found:
            return found
    return None
