from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

from .models import MODEL_REGISTRY, ModelSpec

# Display order intentionally follows Bartowski model-card tables: fidelity first, then smaller options.
TARGET_QUANT_ORDER: tuple[str, ...] = (
    "BF16",
    "Q8_0",
    "Q6_K_L",
    "Q6_K",
    "Q5_K_L",
    "Q5_K_M",
    "Q5_K_S",
    "Q4_K_L",
    "Q4_K_M",
    "Q4_1",
    "Q4_K_S",
    "Q4_0",
    "IQ4_NL",
    "IQ4_XS",
    "Q3_K_XL",
    "IQ3_M",
    "Q3_K_L",
    "Q3_K_M",
    "Q3_K_S",
    "IQ3_XS",
    "IQ3_XXS",
    "Q2_K_L",
    "Q2_K",
    "IQ2_M",
    "IQ2_S",
    "IQ2_XS",
    "IQ2_XXS",
)
DEFAULT_TARGET_QUANT = "Q4_K_M"
_QUANT_LOOKUP = {quant.lower(): quant for quant in TARGET_QUANT_ORDER}
# Longest tokens first prevents Q4_0 or Q2_K from stealing a more specific match.
_QUANT_PATTERN = re.compile(
    r"(?<![A-Z0-9])("
    + "|".join(re.escape(q) for q in sorted(TARGET_QUANT_ORDER, key=len, reverse=True))
    + r")(?![A-Z0-9])",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class TargetQuantSelection:
    quant: str
    files: tuple[str, ...]
    total_size_bytes: int | None = None

    @property
    def split(self) -> bool:
        return len(self.files) > 1 or any("/" in file for file in self.files)

    @property
    def primary_remote_file(self) -> str:
        shards = sorted(self.files)
        first_shards = [item for item in shards if "-00001-of-" in item]
        return first_shards[0] if first_shards else shards[0]

    def primary_local_file(self, root: Path) -> Path:
        return root / self.primary_remote_file


def normalize_quant(value: str) -> str:
    value = value.strip()
    normalized = _QUANT_LOOKUP.get(value.lower())
    if not normalized:
        raise ValueError(f"Unknown target GGUF quant: {value}")
    return normalized


def extract_quant(filename: str) -> str | None:
    match = _QUANT_PATTERN.search(filename)
    return normalize_quant(match.group(1)) if match else None


def catalogue_from_repo_files(
    repo_files: Iterable[str], file_sizes: Mapping[str, int | None] | None = None
) -> dict[str, TargetQuantSelection]:
    grouped: dict[str, list[str]] = {}
    file_sizes = file_sizes or {}
    for remote_file in repo_files:
        if not remote_file.lower().endswith(".gguf"):
            continue
        quant = extract_quant(remote_file)
        if quant:
            grouped.setdefault(quant, []).append(remote_file)
    return {
        quant: TargetQuantSelection(
            quant=quant,
            files=tuple(sorted(grouped[quant])),
            total_size_bytes=(
                sum(file_sizes.get(path, 0) or 0 for path in grouped[quant])
                if any(file_sizes.get(path) is not None for path in grouped[quant])
                else None
            ),
        )
        for quant in TARGET_QUANT_ORDER
        if quant in grouped
    }


def fetch_target_catalogue(
    spec: ModelSpec,
    *,
    revision: str = "main",
    token: str | None = None,
) -> tuple[dict[str, TargetQuantSelection], str]:
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        info = api.model_info(
            repo_id=spec.target_gguf_repo, revision=revision, token=token, files_metadata=True
        )
        repo_files = api.list_repo_files(repo_id=spec.target_gguf_repo, revision=info.sha, token=token)
        file_sizes = {item.rfilename: getattr(item, "size", None) for item in (info.siblings or [])}
    except Exception as exc:
        raise RuntimeError(f"Could not list GGUF files in {spec.target_gguf_repo}: {exc}") from exc
    catalogue = catalogue_from_repo_files(repo_files, file_sizes)
    if not catalogue:
        raise RuntimeError(f"No target GGUF quant files found in {spec.target_gguf_repo}.")
    return catalogue, info.sha


def dry_run_selection(spec: ModelSpec, quant: str) -> TargetQuantSelection:
    quant = normalize_quant(quant)
    suffix = "bf16" if quant == "BF16" else quant
    return TargetQuantSelection(
        quant=quant, files=(f"{spec.target_stem}-{suffix}.gguf",), total_size_bytes=1024
    )


def parse_target_quants(value: str, selected_models: Iterable[str]) -> dict[str, str]:
    selected = tuple(selected_models)
    if not value.strip():
        return {model: DEFAULT_TARGET_QUANT for model in selected}
    parsed: dict[str, str] = {}
    for item in value.split(","):
        if not item.strip():
            continue
        if "=" not in item:
            raise ValueError("Target quant selections must use model=quant, for example e4b=Q4_K_M.")
        key, raw_quant = (piece.strip() for piece in item.split("=", 1))
        key = key.lower()
        if key not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model key in target quant selection: {key}")
        parsed[key] = normalize_quant(raw_quant)
    missing = [key for key in selected if key not in parsed]
    if missing:
        raise ValueError(f"Missing target GGUF quant for: {', '.join(missing)}")
    return {key: parsed[key] for key in selected}
