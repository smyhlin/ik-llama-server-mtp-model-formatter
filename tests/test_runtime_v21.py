from pathlib import Path

from ik_mtp_formatter.hardware import GPUInfo, HardwareProfile
from ik_mtp_formatter.runtime import RuntimeBuildResult, _runtime_matches_profile


def profile_5090() -> HardwareProfile:
    return HardwareProfile(
        system="Linux", distro_id="ubuntu", distro_version="24.04", is_wsl=True,
        total_ram_mib=65536, cpu_name="cpu",
        gpus=(GPUInfo("NVIDIA GeForce RTX 5090", 32768, "596", "12.0", "13.2"),),
        nvcc_path="/usr/local/cuda/bin/nvcc", cuda_toolkit_version="13.2",
        cudart_paths=("/usr/local/cuda/lib64/libcudart.so",),
    )


def test_runtime_manifest_can_be_reused_for_matching_blackwell_binary(tmp_path: Path) -> None:
    server = tmp_path / "llama-server"
    server.write_text("binary")
    result = RuntimeBuildResult(
        source_dir=str(tmp_path), build_dir=str(tmp_path / "build"), llama_server=str(server),
        git_commit="abc", backend="cuda", cuda_architecture="120", cuda_toolkit_version="13.2", commands=(),
    )
    assert _runtime_matches_profile(result, profile_5090()) is True
