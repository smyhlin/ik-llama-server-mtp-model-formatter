from pathlib import Path

from ik_mtp_formatter.hardware import GPUInfo, HardwareProfile
from ik_mtp_formatter.runtime import default_runtime_source, dependency_plan


def wsl_5090_profile(*, toolkit_ready: bool = False) -> HardwareProfile:
    return HardwareProfile(
        system="Linux",
        distro_id="ubuntu",
        distro_version="24.04",
        is_wsl=True,
        total_ram_mib=65536,
        cpu_name="test cpu",
        gpus=(GPUInfo("NVIDIA GeForce RTX 5090", 32607, "596.36", "12.0", "13.2"),),
        nvcc_path="/usr/local/cuda-13.2/bin/nvcc" if toolkit_ready else None,
        cuda_toolkit_version="13.2" if toolkit_ready else None,
        cudart_paths=("/usr/local/cuda-13.2/lib64/libcudart.so",) if toolkit_ready else (),
    )


def test_wsl_5090_plan_installs_toolkit_only_for_driver_supported_cuda(monkeypatch) -> None:
    monkeypatch.setattr("os.geteuid", lambda: 1000)
    plan = dependency_plan(wsl_5090_profile())
    flattened = " ".join(" ".join(command) for command in plan.commands)
    assert plan.toolkit_package == "cuda-toolkit-13-2"
    assert "cuda-toolkit-13-2" in flattened
    assert "cuda-drivers" not in flattened
    assert "nvidia-driver" not in flattened


def test_wsl_windows_mounted_project_defaults_runtime_build_to_linux_cache(tmp_path: Path) -> None:
    source = default_runtime_source(wsl_5090_profile(toolkit_ready=True), Path("/mnt/c/project/work"))
    assert source == Path.home() / ".cache" / "ik-mtp-formatter" / "ik_llama.cpp"
