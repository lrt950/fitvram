"""Read NVIDIA VRAM and system RAM.

`nvidia-smi` is queried when it exists. Tests pass sample text to the parsers
and never need a GPU. On Windows, RAM comes from GlobalMemoryStatusEx. On
Linux, including the machine used to develop this planner, RAM comes from
/proc/meminfo.
"""

from __future__ import annotations

import csv
import io
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass

from fitvram.errors import FitVramError
from fitvram.sizes import MIB

_CUDA_VERSION = re.compile(r"CUDA Version:\s*([0-9]+(?:\.[0-9]+)?)")


@dataclass
class GpuInfo:
    name: str
    vram_total_bytes: int
    vram_free_bytes: int
    driver_version: str

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["vram_total_mib"] = self.vram_total_bytes // MIB
        data["vram_free_mib"] = self.vram_free_bytes // MIB
        return data


@dataclass
class Machine:
    """Memory the planner is allowed to see.

    When `vram_free_bytes` is None, the planner uses the total. Live detection
    fills free memory so a desktop session that already uses the card is not
    treated as empty.
    """

    vram_total_bytes: int
    vram_free_bytes: int | None
    ram_total_bytes: int
    ram_available_bytes: int | None
    gpu_name: str | None = None
    gpu_count: int = 0
    driver_version: str | None = None
    cuda_version: str | None = None
    gpus: list[GpuInfo] | None = None
    nvidia_smi: str = "not-queried"

    def to_dict(self) -> dict[str, object]:
        return {
            "gpu_name": self.gpu_name,
            "gpu_count": self.gpu_count,
            "driver_version": self.driver_version,
            "cuda_version": self.cuda_version,
            "nvidia_smi": self.nvidia_smi,
            "vram_total_mib": self.vram_total_bytes // MIB,
            "vram_free_mib": None
            if self.vram_free_bytes is None
            else self.vram_free_bytes // MIB,
            "ram_total_mib": self.ram_total_bytes // MIB,
            "ram_available_mib": None
            if self.ram_available_bytes is None
            else self.ram_available_bytes // MIB,
            "gpus": [gpu.to_dict() for gpu in self.gpus or []],
        }


def parse_nvidia_smi_csv(text: str) -> list[GpuInfo]:
    """Parse `nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv,noheader,nounits`."""

    gpus: list[GpuInfo] = []
    for row in csv.reader(io.StringIO(text)):
        cells = [cell.strip() for cell in row]
        if not cells or cells == [""]:
            continue
        if len(cells) < 4:
            raise FitVramError(f"unexpected nvidia-smi row: {row!r}")
        name, total, free, driver = cells[0], cells[1], cells[2], cells[3]
        try:
            total_mib = int(float(total))
            free_mib = int(float(free))
        except ValueError as exc:
            raise FitVramError(f"nvidia-smi memory values are not numbers: {row!r}") from exc
        if total_mib < 0 or free_mib < 0:
            raise FitVramError(f"nvidia-smi reported negative memory: {row!r}")
        gpus.append(
            GpuInfo(
                name=name,
                vram_total_bytes=total_mib * MIB,
                vram_free_bytes=min(free_mib, total_mib) * MIB,
                driver_version=driver,
            )
        )
    return gpus


def parse_cuda_version(header: str) -> str | None:
    match = _CUDA_VERSION.search(header)
    if not match:
        return None
    return match.group(1)


def parse_meminfo(text: str) -> tuple[int, int]:
    """Return (total_bytes, available_bytes) from /proc/meminfo contents."""

    values: dict[str, int] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, raw = line.split(":", 1)
        parts = raw.split()
        if not parts:
            continue
        try:
            number = int(parts[0])
        except ValueError:
            continue
        multiplier = 1024 if len(parts) > 1 and parts[1].lower() == "kb" else 1
        values[key.strip()] = number * multiplier
    if "MemTotal" not in values:
        raise FitVramError("meminfo has no MemTotal")
    available = values.get("MemAvailable", values.get("MemFree", 0))
    return values["MemTotal"], min(available, values["MemTotal"])


def _run(args: list[str], timeout: float = 10) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def detect_gpus() -> tuple[list[GpuInfo], str | None, str]:
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return [], None, "missing"
    try:
        queried = _run(
            [
                executable,
                "--query-gpu=name,memory.total,memory.free,driver_version",
                "--format=csv,noheader,nounits",
            ]
        )
    except (OSError, subprocess.TimeoutExpired):
        return [], None, "error"
    if queried.returncode != 0:
        return [], None, "error"
    try:
        gpus = parse_nvidia_smi_csv(queried.stdout)
    except FitVramError:
        return [], None, "error"
    cuda = None
    try:
        header = _run([executable])
    except (OSError, subprocess.TimeoutExpired):
        header = None
    if header is not None and header.returncode == 0:
        cuda = parse_cuda_version(header.stdout)
    return gpus, cuda, "ok"


def detect_ram() -> tuple[int, int]:
    if sys.platform == "win32":
        return _ram_windows()
    return _ram_posix()


def _ram_posix() -> tuple[int, int]:
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            text = handle.read()
    except OSError as exc:
        raise FitVramError(f"could not read /proc/meminfo ({exc})") from exc
    return parse_meminfo(text)


def _ram_windows() -> tuple[int, int]:
    import ctypes

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise FitVramError("GlobalMemoryStatusEx failed")
    total = int(status.ullTotalPhys)
    available = min(int(status.ullAvailPhys), total)
    return total, available


def detect_machine() -> Machine:
    gpus, cuda, status = detect_gpus()
    ram_total, ram_available = detect_ram()
    primary = None
    if gpus:
        primary = max(gpus, key=lambda gpu: (gpu.vram_free_bytes, gpu.vram_total_bytes))
    return Machine(
        vram_total_bytes=0 if primary is None else primary.vram_total_bytes,
        vram_free_bytes=None if primary is None else primary.vram_free_bytes,
        ram_total_bytes=ram_total,
        ram_available_bytes=ram_available,
        gpu_name=None if primary is None else primary.name,
        gpu_count=len(gpus),
        driver_version=None if primary is None else primary.driver_version,
        cuda_version=cuda,
        gpus=gpus,
        nvidia_smi=status,
    )


def machine_from_overrides(
    *,
    vram_mib: int | None,
    vram_free_mib: int | None,
    ram_mib: int | None,
    ram_free_mib: int | None,
    detected: Machine | None = None,
) -> Machine:
    """Build the machine view. Explicit MiB flags replace detection."""

    if vram_mib is None or ram_mib is None:
        if detected is None:
            detected = detect_machine()
        if vram_mib is None and detected.gpu_count < 1:
            raise FitVramError(
                "nvidia-smi 没有报告 NVIDIA GPU。请安装 Windows 版 NVIDIA 驱动，新开一个终端，"
                "确认 nvidia-smi 能打印表格。没有显卡时可以用 --vram-mib 和 --ram-mib 做干跑。"
            )
        if ram_mib is None and detected.ram_total_bytes <= 0:
            raise FitVramError("could not read system RAM; pass --ram-mib")
    else:
        detected = detected or Machine(
            vram_total_bytes=0,
            vram_free_bytes=None,
            ram_total_bytes=0,
            ram_available_bytes=None,
        )

    if vram_mib is not None and vram_mib < 0:
        raise FitVramError("--vram-mib cannot be negative")
    if ram_mib is not None and ram_mib <= 0:
        raise FitVramError("--ram-mib must be positive")

    vram_total = detected.vram_total_bytes if vram_mib is None else vram_mib * MIB
    ram_total = detected.ram_total_bytes if ram_mib is None else ram_mib * MIB
    if vram_free_mib is None:
        vram_free = detected.vram_free_bytes if vram_mib is None else None
    else:
        if vram_free_mib < 0:
            raise FitVramError("--vram-free-mib cannot be negative")
        vram_free = min(vram_free_mib, vram_total // MIB) * MIB
    if ram_free_mib is None:
        ram_free = detected.ram_available_bytes if ram_mib is None else None
    else:
        if ram_free_mib < 0:
            raise FitVramError("--ram-free-mib cannot be negative")
        ram_free = min(ram_free_mib, ram_total // MIB) * MIB

    return Machine(
        vram_total_bytes=vram_total,
        vram_free_bytes=vram_free,
        ram_total_bytes=ram_total,
        ram_available_bytes=ram_free,
        gpu_name=detected.gpu_name if vram_mib is None else detected.gpu_name,
        gpu_count=detected.gpu_count if vram_mib is None else max(detected.gpu_count, 1 if vram_mib else 0),
        driver_version=detected.driver_version,
        cuda_version=detected.cuda_version,
        gpus=detected.gpus,
        nvidia_smi=detected.nvidia_smi,
    )
