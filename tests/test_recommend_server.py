import json
from pathlib import Path

from ik_mtp_formatter.hardware import GPUInfo, HardwareProfile
from ik_mtp_formatter.recommend import recommend_models
import pytest

from ik_mtp_formatter.server import ServerLaunchError, select_profile, serve_plan
from ik_mtp_formatter.targets import TargetQuantSelection


def profile_5090() -> HardwareProfile:
    return HardwareProfile(
        system="Linux",
        distro_id="ubuntu",
        distro_version="24.04",
        is_wsl=True,
        total_ram_mib=65536,
        cpu_name="cpu",
        gpus=(GPUInfo("NVIDIA GeForce RTX 5090", 32768, "596", "12.0", "13.2"),),
        nvcc_path="/usr/local/cuda/bin/nvcc",
        cuda_toolkit_version="13.2",
        cudart_paths=("/usr/local/cuda/lib64/libcudart.so",),
    )


def test_recommendation_uses_remote_sizes_and_conservative_vram_fit() -> None:
    gib = 1024**3
    catalogues = {
        "e2b": {"Q8_0": TargetQuantSelection("Q8_0", ("e2.gguf",), 4 * gib)},
        "e4b": {"Q8_0": TargetQuantSelection("Q8_0", ("e4.gguf",), 8 * gib)},
        "26b-a4b": {"Q5_K_M": TargetQuantSelection("Q5_K_M", ("26.gguf",), 19 * gib)},
        "31b": {
            "Q8_0": TargetQuantSelection("Q8_0", ("31-q8.gguf",), 35 * gib),
            "Q5_K_M": TargetQuantSelection("Q5_K_M", ("31-q5.gguf",), 21 * gib),
        },
    }
    result = recommend_models(profile_5090(), policy="quality", catalogues=catalogues)
    assert result.recommended_model == "31b"
    assert result.target_quants["31b"] == "Q5_K_M"


def test_best_serve_profile_uses_benchmark_winner(tmp_path: Path) -> None:
    plan = {
        "profiles": [
            {"id": "baseline", "assistant_format": None, "args": []},
            {"id": "mtp-q8", "assistant_format": "q8_0", "draft_max": 1, "args": ["--spec-type", "mtp"]},
        ]
    }
    (tmp_path / "benchmark_results.json").write_text(
        json.dumps({"measurements": [{"profile_id": "mtp-q8", "assistant_format": "q8_0", "wall_tokens_per_second": 100.0}]})
    )
    assert select_profile(plan, tmp_path, "best")["id"] == "mtp-q8"


def test_server_refuses_unprotected_external_bind(tmp_path: Path) -> None:
    with pytest.raises(ServerLaunchError):
        serve_plan(
            plan_path=tmp_path / "missing.json",
            llama_server=tmp_path / "llama-server",
            host="0.0.0.0",
            api_key=None,
        )


def test_best_serve_profile_prefers_aggregated_recommendation_file(tmp_path: Path) -> None:
    plan = {
        "profiles": [
            {"id": "mtp-outlier", "assistant_format": "q8_0", "args": []},
            {"id": "mtp-stable", "assistant_format": "q8_0", "args": []},
        ]
    }
    (tmp_path / "benchmark_results.json").write_text(
        json.dumps({"measurements": [{"profile_id": "mtp-outlier", "assistant_format": "q8_0", "wall_tokens_per_second": 999.0}]})
    )
    (tmp_path / "recommended_serve_profile.json").write_text(
        json.dumps({"selected_profile_id": "mtp-stable"})
    )
    assert select_profile(plan, tmp_path, "best")["id"] == "mtp-stable"


def test_recommendation_uses_currently_available_vram_not_only_capacity() -> None:
    gib = 1024**3
    constrained = HardwareProfile(
        system="Linux", distro_id="ubuntu", distro_version="24.04", is_wsl=True,
        total_ram_mib=65536, cpu_name="cpu",
        gpus=(GPUInfo("NVIDIA GeForce RTX 5090", 32768, "596", "12.0", "13.2", memory_free_mib=17000),),
        nvcc_path="/usr/local/cuda/bin/nvcc", cuda_toolkit_version="13.2",
        cudart_paths=("/usr/local/cuda/lib64/libcudart.so",),
    )
    catalogues = {
        key: {"Q8_0": TargetQuantSelection("Q8_0", (f"{key}.gguf",), 4 * gib)}
        for key in ("e2b", "e4b")
    }
    catalogues.update({
        "26b-a4b": {"Q6_K_L": TargetQuantSelection("Q6_K_L", ("26.gguf",), 21 * gib), "Q4_K_M": TargetQuantSelection("Q4_K_M", ("26q4.gguf",), 14 * gib)},
        "31b": {"Q5_K_L": TargetQuantSelection("Q5_K_L", ("31.gguf",), 21 * gib), "IQ3_M": TargetQuantSelection("IQ3_M", ("31iq.gguf",), 12 * gib)},
    })
    result = recommend_models(constrained, policy="quality", catalogues=catalogues)
    assert result.target_quants["31b"] == "IQ3_M"
