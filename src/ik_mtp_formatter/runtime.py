from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Sequence

from .hardware import HardwareProfile, detect_hardware


class RuntimeSetupError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class DependencyPlan:
    supported: bool
    toolkit_package: str | None
    commands: tuple[tuple[str, ...], ...]
    notes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RuntimeBuildResult:
    source_dir: str
    build_dir: str
    llama_server: str
    git_commit: str | None
    backend: str
    cuda_architecture: str | None
    cuda_toolkit_version: str | None
    commands: tuple[tuple[str, ...], ...]


def _cuda_package_from_driver(profile: HardwareProfile) -> str | None:
    gpu = profile.primary_gpu
    if not gpu or not gpu.driver_cuda_max:
        return None
    major, minor = gpu.driver_cuda_max.split(".", 1)
    return f"cuda-toolkit-{major}-{minor}"


def dependency_plan(profile: HardwareProfile) -> DependencyPlan:
    base = ("build-essential", "git", "libcurl4-openssl-dev", "curl", "libgomp1", "cmake", "ccache")
    notes: list[str] = []
    if profile.system != "Linux" or profile.distro_id not in {"ubuntu", "debian"}:
        return DependencyPlan(
            supported=False,
            toolkit_package=None,
            commands=(),
            notes=("Automatic package installation currently supports Ubuntu/Debian Linux and WSL only.",),
        )
    prefix: tuple[str, ...] = () if os.geteuid() == 0 else ("sudo",)
    commands: list[tuple[str, ...]] = [prefix + ("apt-get", "update"), prefix + ("apt-get", "install", "-y", *base)]
    toolkit_package = None
    if profile.has_nvidia_gpu and not profile.cuda_toolkit_ready:
        toolkit_package = _cuda_package_from_driver(profile)
        if not toolkit_package:
            notes.append("A CUDA-capable GPU was detected but the driver CUDA maximum could not be read.")
        elif profile.is_wsl:
            notes.append("WSL detected: installs the toolkit-only package and never installs a Linux NVIDIA driver.")
            commands.extend(
                [
                    ("bash", "-lc", "cd /tmp && curl -fsSL -o cuda-keyring.deb https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb"),
                    prefix + ("dpkg", "-i", "/tmp/cuda-keyring.deb"),
                    prefix + ("apt-get", "update"),
                    prefix + ("apt-get", "install", "-y", toolkit_package),
                ]
            )
        else:
            notes.append(
                "Native Linux NVIDIA toolkit installation is not auto-applied because driver packaging varies; install a compatible CUDA toolkit manually or use WSL mode."
            )
    elif profile.cuda_toolkit_ready:
        notes.append("CUDA Toolkit and libcudart are already present; CUDA compilation can proceed.")
    elif not profile.has_nvidia_gpu:
        notes.append("No NVIDIA GPU detected; the runtime will be compiled for CPU unless CUDA later becomes available.")
    return DependencyPlan(supported=True, toolkit_package=toolkit_package, commands=tuple(commands), notes=tuple(notes))


def _display_command(command: Sequence[str]) -> str:
    return " ".join(command)


def run_dependency_plan(plan: DependencyPlan, emit: Callable[[str], None] = print) -> None:
    if not plan.supported:
        raise RuntimeSetupError("Automatic dependency installation is not supported on this platform.")
    for command in plan.commands:
        emit(f"$ {_display_command(command)}")
        result = subprocess.run(list(command), check=False)
        if result.returncode != 0:
            raise RuntimeSetupError(f"Dependency installation command failed: {_display_command(command)}")


def _git_commit(source_dir: Path) -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(source_dir), "rev-parse", "HEAD"], text=True).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def _cuda_root(nvcc_path: str | None) -> Path | None:
    if not nvcc_path:
        return None
    path = Path(nvcc_path).resolve()
    if path.parent.name == "bin":
        return path.parent.parent
    return None


def default_runtime_source(profile: HardwareProfile, work_root: Path) -> Path:
    if profile.is_wsl and str(work_root.resolve()).startswith("/mnt/"):
        return Path.home() / ".cache" / "ik-mtp-formatter" / "ik_llama.cpp"
    return work_root / "ik_llama.cpp"


def prepare_runtime_source(
    source_dir: Path,
    *,
    repo: str,
    ref: str,
    emit: Callable[[str], None] = print,
) -> None:
    source_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        if not (source_dir / ".git").exists():
            emit(f"Cloning ik_llama.cpp into {source_dir}")
            subprocess.run(["git", "clone", repo, str(source_dir)], check=True)
        emit(f"Updating ik_llama.cpp checkout to {ref}")
        subprocess.run(["git", "-C", str(source_dir), "fetch", "origin", ref, "--tags"], check=True)
        subprocess.run(["git", "-C", str(source_dir), "checkout", "--force", "FETCH_HEAD"], check=True)
        subprocess.run(["git", "-C", str(source_dir), "submodule", "update", "--init", "--recursive"], check=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeSetupError(f"Failed to clone/update ik_llama.cpp at ref {ref}.") from exc


def _runtime_matches_profile(result: RuntimeBuildResult | None, profile: HardwareProfile) -> bool:
    if not result or not Path(result.llama_server).exists():
        return False
    expected_backend = "cuda" if profile.has_nvidia_gpu else "cpu"
    if result.backend != expected_backend:
        return False
    if expected_backend == "cuda" and result.cuda_architecture != profile.recommended_cuda_architecture:
        return False
    return True


def reusable_runtime(work_root: Path, profile: HardwareProfile) -> RuntimeBuildResult | None:
    source = default_runtime_source(profile, work_root)
    manifest = load_runtime_manifest(source.parent / "runtime_manifest.json")
    return manifest if _runtime_matches_profile(manifest, profile) else None


def build_runtime(
    profile: HardwareProfile,
    *,
    source_dir: Path,
    build_dir: Path | None = None,
    repo: str = "https://github.com/ikawrakow/ik_llama.cpp.git",
    ref: str = "main",
    clean: bool = False,
    jobs: int | None = None,
    emit: Callable[[str], None] = print,
    reuse_existing: bool = False,
) -> RuntimeBuildResult:
    if reuse_existing and not clean:
        existing = load_runtime_manifest(source_dir.parent / "runtime_manifest.json")
        if _runtime_matches_profile(existing, profile):
            assert existing is not None
            emit(f"Reusing compatible compiled llama-server: {existing.llama_server}")
            emit("Use --clean-build to fetch/rebuild the runtime explicitly.")
            return existing
    prepare_runtime_source(source_dir, repo=repo, ref=ref, emit=emit)
    build_dir = build_dir or source_dir / "build-mtp-runtime"
    if clean and build_dir.exists():
        shutil.rmtree(build_dir)
    cmake = ["cmake", "-B", str(build_dir), "-S", str(source_dir), "-DGGML_NATIVE=ON", "-DCMAKE_BUILD_TYPE=Release"]
    backend = "cpu"
    arch = None
    if profile.has_nvidia_gpu:
        if not profile.cuda_toolkit_ready:
            raise RuntimeSetupError(
                "NVIDIA GPU detected but CUDA Toolkit/libcudart are missing. Run `ik-mtp-formatter setup --install` first."
            )
        backend = "cuda"
        arch = profile.recommended_cuda_architecture
        cmake.append("-DGGML_CUDA=ON")
        if arch:
            cmake.append(f"-DCMAKE_CUDA_ARCHITECTURES={arch}")
        if profile.nvcc_path:
            cmake.append(f"-DCMAKE_CUDA_COMPILER={profile.nvcc_path}")
        root = _cuda_root(profile.nvcc_path)
        if root:
            cmake.append(f"-DCUDAToolkit_ROOT={root}")
    jobs = jobs or max(1, os.cpu_count() or 1)
    # Building only the API runtime target avoids spending time compiling unrelated tests and tools.
    build = ["cmake", "--build", str(build_dir), "--config", "Release", "--target", "llama-server", "-j", str(jobs)]
    commands = (tuple(cmake), tuple(build))
    for command in commands:
        emit(f"$ {_display_command(command)}")
        try:
            subprocess.run(command, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeSetupError(f"Runtime build command failed: {_display_command(command)}") from exc
    server = build_dir / "bin" / "llama-server"
    if not server.exists():
        matches = list(build_dir.rglob("llama-server"))
        server = matches[0] if matches else server
    if not server.exists():
        raise RuntimeSetupError(f"Build completed but llama-server was not found below {build_dir}.")
    version_output = subprocess.check_output([str(server), "--version"], text=True, stderr=subprocess.STDOUT)
    emit(version_output.strip())
    result = RuntimeBuildResult(
        source_dir=str(source_dir),
        build_dir=str(build_dir),
        llama_server=str(server),
        git_commit=_git_commit(source_dir),
        backend=backend,
        cuda_architecture=arch,
        cuda_toolkit_version=profile.cuda_toolkit_version,
        commands=commands,
    )
    manifest = source_dir.parent / "runtime_manifest.json"
    manifest.write_text(json.dumps(asdict(result), indent=2) + "\n", encoding="utf-8")
    return result


def load_runtime_manifest(path: Path) -> RuntimeBuildResult | None:
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["commands"] = tuple(tuple(item) for item in raw.get("commands", []))
        return RuntimeBuildResult(**raw)
    except (json.JSONDecodeError, TypeError):
        return None


def find_llama_server(work_root: Path, profile: HardwareProfile | None = None) -> Path | None:
    profile = profile or detect_hardware()
    source_options = [default_runtime_source(profile, work_root), work_root / "ik_llama.cpp"]
    for source in source_options:
        for relative in ("build-mtp-runtime/bin/llama-server", "build/bin/llama-server"):
            candidate = source / relative
            if candidate.exists():
                return candidate
    return None
