from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

from .models import FORMAT_LABELS, MODEL_REGISTRY
from .targets import normalize_quant

VALID_STAGES = ("download", "optimize", "target_download", "benchmark", "upload")


def load_dotenv(path: Path) -> None:
    """Load uncomplicated KEY=VALUE files without adding another dependency."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def _cached_hf_token() -> str | None:
    try:
        from huggingface_hub import get_token

        return get_token()
    except Exception:
        return None


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(slots=True)
class PipelineConfig:
    models: tuple[str, ...]
    formats: tuple[str, ...]
    stages: tuple[str, ...] = ("download", "optimize")
    target_quants: dict[str, str] = field(default_factory=dict)
    work_root: Path = field(default_factory=lambda: Path("work"))
    output_root: Path = field(default_factory=lambda: Path("outputs"))
    benchmark_root: Path = field(default_factory=lambda: Path("benchmarks"))
    converter_source_dir: Path | None = None
    converter_venv_dir: Path | None = None
    source_revision: str = "main"
    target_revision: str = "main"
    ik_repo: str = "https://github.com/ikawrakow/ik_llama.cpp.git"
    ik_ref: str = "main"
    hf_namespace: str | None = None
    hf_token: str | None = None
    private: bool = False
    install_converter_requirements: bool = True
    force: bool = False
    dry_run: bool = False
    benchmark_draft_max: tuple[int, ...] = (1, 2, 3)
    include_spec_autotune: bool = True
    target_gpu_layers: int = 999
    draft_gpu_layers: int = 99
    context_size: int = 4096
    benchmark_tokens: int = 128
    llama_server: Path | None = None
    execute_benchmarks: bool = False
    benchmark_port: int = 8090
    benchmark_repetitions: int = 1
    benchmark_warmup_requests: int = 1
    benchmark_continue_on_error: bool = True

    @classmethod
    def with_environment(
        cls,
        *,
        models: Iterable[str],
        formats: Iterable[str],
        stages: Iterable[str],
        **overrides: object,
    ) -> "PipelineConfig":
        defaults: dict[str, object] = {
            "models": tuple(models),
            "formats": tuple(formats),
            "stages": tuple(stages),
            "work_root": Path(os.environ.get("WORK_ROOT", "work")),
            "output_root": Path(os.environ.get("OUTPUT_ROOT", "outputs")),
            "benchmark_root": Path(os.environ.get("BENCHMARK_ROOT", "benchmarks")),
            "source_revision": os.environ.get("SOURCE_REVISION", "main"),
            "target_revision": os.environ.get("TARGET_REVISION", "main"),
            "ik_repo": os.environ.get("IK_REPO", "https://github.com/ikawrakow/ik_llama.cpp.git"),
            "ik_ref": os.environ.get("IK_REF", "main"),
            "hf_namespace": os.environ.get("HF_NAMESPACE") or None,
            "hf_token": os.environ.get("HF_TOKEN") or _cached_hf_token(),
            "private": _env_bool("HF_PRIVATE"),
        }
        defaults.update({key: value for key, value in overrides.items() if value is not None})
        cfg = cls(**defaults)  # type: ignore[arg-type]
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if not self.models:
            raise ValueError("Select at least one model.")
        if not self.formats:
            raise ValueError("Select at least one assistant output format.")
        unknown_models = [m for m in self.models if m not in MODEL_REGISTRY]
        unknown_formats = [fmt for fmt in self.formats if fmt not in FORMAT_LABELS]
        unknown_stages = [stage for stage in self.stages if stage not in VALID_STAGES]
        if unknown_models:
            raise ValueError(f"Unknown model key(s): {', '.join(unknown_models)}")
        if unknown_formats:
            raise ValueError(f"Unknown output format(s): {', '.join(unknown_formats)}")
        if unknown_stages:
            raise ValueError(f"Unknown stage(s): {', '.join(unknown_stages)}")
        if "upload" in self.stages and not self.hf_token and not self.dry_run:
            raise ValueError(
                "The upload stage requires HF_TOKEN, a token entered in the TUI, or an existing `hf auth login` session."
            )
        if {"target_download", "benchmark"} & set(self.stages):
            missing = [model for model in self.models if model not in self.target_quants]
            if missing:
                raise ValueError(f"Select a target GGUF quant for: {', '.join(missing)}")
            for key in self.models:
                self.target_quants[key] = normalize_quant(self.target_quants[key])
        if "benchmark" in self.stages and not (
            "optimize" in self.stages or self.output_root.exists() or self.dry_run
        ):
            raise ValueError(
                "Benchmark preparation needs assistant GGUF outputs. Include optimize or provide an existing output root."
            )
        if self.execute_benchmarks and "benchmark" not in self.stages:
            raise ValueError("execute_benchmarks requires the benchmark stage.")
        if self.execute_benchmarks and not self.llama_server and not self.dry_run:
            raise ValueError("Running benchmarks requires a path to the ik_llama.cpp llama-server binary.")
        if any(value < 1 for value in self.benchmark_draft_max):
            raise ValueError("All --draft-max benchmark values must be positive integers.")
        if self.context_size < 128 or self.benchmark_tokens < 1:
            raise ValueError("Benchmark context/tokens values are invalid.")
        if self.benchmark_repetitions < 1 or self.benchmark_warmup_requests < 0:
            raise ValueError("Benchmark repetitions/warmup values are invalid.")

    def public_summary(self) -> dict[str, object]:
        result = asdict(self)
        for field_name in ("work_root", "output_root", "benchmark_root", "converter_source_dir", "converter_venv_dir", "llama_server"):
            value = result.get(field_name)
            result[field_name] = str(value) if value is not None else None
        result["hf_token"] = "configured" if self.hf_token else "not configured"
        return result
