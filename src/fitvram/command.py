"""Turn a plan into a llama.cpp argument list.

The executable is not included. `llama-cli.exe` and `llama-server.exe` share
these flags in the pinned llama.cpp build.
"""

from __future__ import annotations

import re

from fitvram.planner import Plan
from fitvram.sizes import MIB

_PLAIN = re.compile(r"[A-Za-z0-9_./:\\=+,-]+")


def build_args(
    plan: Plan,
    model_path: str,
    *,
    server: bool = False,
    host: str = "127.0.0.1",
    port: int = 8080,
    extra: list[str] | None = None,
) -> list[str]:
    args = [
        "-m",
        model_path,
        "-ngl",
        plan.n_gpu_layers_arg,
        "-c",
        str(plan.context_length),
        "--load-mode",
        plan.load_mode,
    ]
    if plan.upstream_fit:
        target = max(1, plan.vram_reserve_bytes // MIB)
        args.extend(
            [
                "--fit",
                "on",
                "--fit-target",
                str(target),
                "--fit-ctx",
                str(plan.context_length),
            ]
        )
    else:
        args.extend(["--fit", "off"])
    if plan.cpu_moe:
        args.append("--cpu-moe")
    if plan.moe_cache_mib > 0:
        args.extend(["--moe-cache-mib", str(plan.moe_cache_mib)])
    args.extend(
        [
            "-ctk",
            plan.cache_type_k,
            "-ctv",
            plan.cache_type_v,
        ]
    )
    if plan.flash_attn:
        args.extend(["-fa", plan.flash_attn])
    if not plan.kv_offload:
        args.append("--no-kv-offload")
    args.extend(["-b", str(plan.batch_size), "-ub", str(plan.ubatch_size)])
    if plan.parallel != 1:
        args.extend(["-np", str(plan.parallel)])
    if server:
        args.extend(["--host", host, "--port", str(port)])
    if extra:
        args.extend(extra)
    return args


def quote_powershell(token: str) -> str:
    """Quote one argument for a PowerShell command line. Single quotes are literal."""

    if token and _PLAIN.fullmatch(token):
        return token
    return "'" + token.replace("'", "''") + "'"


def format_command(executable: str, args: list[str]) -> str:
    return " ".join(quote_powershell(part) for part in [executable, *args])
