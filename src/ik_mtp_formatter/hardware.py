from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Sequence

CommandRunner = Callable[[Sequence[str]], str]

_GPU_CC_FALLBACKS: tuple[tuple[str, str], ...] = (
    ("RTX 5090", "12.0"),
    ("RTX 5080", "12.0"),
    ("RTX 5070", "12.0"),
    ("RTX 4090", "8.9"),
    ("RTX 4080", "8.9"),
    ("RTX 4070", "8.9"),
    ("RTX 3090", "8.6"),
    ("RTX 3080", "8.6"),
    ("RTX 3070", "8.6"),
    ("RTX 3060", "8.6"),
    ("RTX 2080", "7.5"),
    ("RTX 2070", "7.5"),
    ("RTX 2060", "7.5"),
)


@dataclass(frozen=True, slots=True)
class GPUInfo:
    name: str
    memory_mib: int
    driver_version: str | None = None
    compute_capability: str | None = None
    driver_cuda_max: str | None = None
    memory_free_mib: int | None = None

    @property
    def available_memory_mib(self) -> int:
        return self.memory_free_mib if self.memory_free_mib is not None else self.memory_mib

    @property
    def cuda_architecture(self) -> str | None:
        return self.compute_capability.replace(".", "") if self.compute_capability else None


@dataclass(frozen=True, slots=True)
class HardwareProfile:
    system: str
    distro_id: str | None
    distro_version: str | None
    is_wsl: bool
    total_ram_mib: int | None
    cpu_name: str | None
    gpus: tuple[GPUInfo, ...]
    nvcc_path: str | None
    cuda_toolkit_version: str | None
    cudart_paths: tuple[str, ...]

    @property
    def primary_gpu(self) -> GPUInfo | None:
        return max(self.gpus, key=lambda item: item.memory_mib, default=None)

    @property
    def has_nvidia_gpu(self) -> bool:
        return bool(self.gpus)

    @property
    def cuda_toolkit_ready(self) -> bool:
        return bool(self.nvcc_path and self.cudart_paths)

    @property
    def recommended_cuda_architecture(self) -> str | None:
        gpu = self.primary_gpu
        return gpu.cuda_architecture if gpu else None

    def as_json(self) -> dict[str, object]:
        result = asdict(self)
        result["primary_gpu"] = asdict(self.primary_gpu) if self.primary_gpu else None
        result["cuda_toolkit_ready"] = self.cuda_toolkit_ready
        result["recommended_cuda_architecture"] = self.recommended_cuda_architecture
        return result


def _capture(command: Sequence[str]) -> str:
    try:
        return subprocess.check_output(list(command), text=True, stderr=subprocess.STDOUT).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return ""


def _read_os_release() -> tuple[str | None, str | None]:
    path = Path("/etc/os-release")
    if not path.exists():
        return None, None
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key] = value.strip().strip('"')
    return values.get("ID"), values.get("VERSION_ID")


def _detect_wsl() -> bool:
    if os.environ.get("WSL_DISTRO_NAME") or os.environ.get("WSL_INTEROP"):
        return True
    for path in (Path("/proc/sys/kernel/osrelease"), Path("/proc/version")):
        if path.exists() and "microsoft" in path.read_text(encoding="utf-8").lower():
            return True
    return False


def _fallback_compute_capability(name: str) -> str | None:
    upper = name.upper()
    for key, capability in _GPU_CC_FALLBACKS:
        if key.upper() in upper:
            return capability
    return None


def _cuda_max_from_smi(output: str) -> str | None:
    match = re.search(r"CUDA Version:\s*([0-9]+\.[0-9]+)", output)
    return match.group(1) if match else None


def _query_gpus(runner: CommandRunner) -> tuple[GPUInfo, ...]:
    smi = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
    banner = runner([smi])
    driver_cuda_max = _cuda_max_from_smi(banner)
    output = runner(
        [
            smi,
            "--query-gpu=name,memory.total,memory.free,driver_version,compute_cap",
            "--format=csv,noheader,nounits",
        ]
    )
    with_cc = True
    if not output:
        with_cc = False
        output = runner(
            [smi, "--query-gpu=name,memory.total,memory.free,driver_version", "--format=csv,noheader,nounits"]
        )
    gpus: list[GPUInfo] = []
    for line in output.splitlines():
        pieces = [piece.strip() for piece in line.split(",")]
        if len(pieces) < 2:
            continue
        try:
            memory_mib = int(float(pieces[1]))
        except ValueError:
            continue
        try:
            memory_free_mib = int(float(pieces[2])) if len(pieces) > 2 else None
        except ValueError:
            memory_free_mib = None
        capability = pieces[4] if with_cc and len(pieces) > 4 else _fallback_compute_capability(pieces[0])
        gpus.append(
            GPUInfo(
                name=pieces[0],
                memory_mib=memory_mib,
                driver_version=pieces[3] if len(pieces) > 3 else None,
                compute_capability=capability,
                driver_cuda_max=driver_cuda_max,
                memory_free_mib=memory_free_mib,
            )
        )
    return tuple(gpus)


def _find_nvcc() -> str | None:
    discovered = shutil.which("nvcc")
    if discovered:
        return discovered
    candidates = sorted(Path("/usr/local").glob("cuda*/bin/nvcc"), reverse=True)
    return str(candidates[0]) if candidates else None


def _find_cudart(runner: CommandRunner) -> tuple[str, ...]:
    ldconfig = runner(["bash", "-lc", "ldconfig -p 2>/dev/null | grep libcudart || true"])
    paths = {
        match.group(1)
        for line in ldconfig.splitlines()
        if (match := re.search(r"=>\s+(\S+)", line))
    }
    for pattern in ("cuda*/lib64/libcudart.so*", "cuda*/targets/x86_64-linux/lib/libcudart.so*"):
        paths.update(str(path) for path in Path("/usr/local").glob(pattern) if path.is_file())
    return tuple(sorted(paths))


def _toolkit_version(nvcc_path: str | None, runner: CommandRunner) -> str | None:
    if not nvcc_path:
        return None
    output = runner([nvcc_path, "--version"])
    match = re.search(r"release\s+([0-9]+\.[0-9]+)", output)
    return match.group(1) if match else None


def detect_hardware(runner: CommandRunner = _capture) -> HardwareProfile:
    distro_id, distro_version = _read_os_release()
    meminfo = Path("/proc/meminfo")
    ram_mib: int | None = None
    if meminfo.exists():
        match = re.search(r"MemTotal:\s+(\d+)\s+kB", meminfo.read_text(encoding="utf-8"))
        ram_mib = int(match.group(1)) // 1024 if match else None
    cpu_name = None
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        match = re.search(r"model name\s*:\s*(.+)", cpuinfo.read_text(encoding="utf-8"))
        cpu_name = match.group(1).strip() if match else None
    nvcc_path = _find_nvcc()
    cudart_paths = _find_cudart(runner)
    return HardwareProfile(
        system=platform.system(),
        distro_id=distro_id,
        distro_version=distro_version,
        is_wsl=_detect_wsl(),
        total_ram_mib=ram_mib,
        cpu_name=cpu_name,
        gpus=_query_gpus(runner),
        nvcc_path=nvcc_path,
        cuda_toolkit_version=_toolkit_version(nvcc_path, runner),
        cudart_paths=cudart_paths,
    )


def write_hardware_report(profile: HardwareProfile, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile.as_json(), indent=2) + "\n", encoding="utf-8")
    return path
