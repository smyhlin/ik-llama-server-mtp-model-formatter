from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ModelSpec:
    key: str
    display_name: str
    assistant_repo: str
    target_repo: str
    target_gguf_repo: str
    target_family: str
    architecture: str
    publish_folder: str

    @property
    def target_stem(self) -> str:
        return self.target_repo.split("/", 1)[1]

    def artifact_filename(self, output_format: str) -> str:
        if output_format not in FORMAT_LABELS:
            raise ValueError(f"Unsupported output format: {output_format}")
        base = self.assistant_repo.split("/", 1)[1]
        return f"{base}-{FORMAT_LABELS[output_format]}.gguf"


FORMAT_LABELS: dict[str, str] = {
    "bf16": "BF16",
    "q8_0": "Q8_0",
}

FORMAT_DESCRIPTIONS: dict[str, str] = {
    "bf16": "BF16 reference-quality assistant GGUF; largest output and best fidelity.",
    "q8_0": "Q8_0 assistant GGUF; near-reference fidelity with smaller disk and transfer cost.",
}

MODEL_REGISTRY: dict[str, ModelSpec] = {
    "e2b": ModelSpec(
        key="e2b",
        display_name="Gemma 4 E2B IT Assistant",
        assistant_repo="google/gemma-4-E2B-it-assistant",
        target_repo="google/gemma-4-E2B-it",
        target_gguf_repo="bartowski/google_gemma-4-E2B-it-GGUF",
        target_family="Gemma 4 E2B IT",
        architecture="dense / per-layer embeddings",
        publish_folder="gemma-4-E2B-it-assistant-GGUF-ik",
    ),
    "e4b": ModelSpec(
        key="e4b",
        display_name="Gemma 4 E4B IT Assistant",
        assistant_repo="google/gemma-4-E4B-it-assistant",
        target_repo="google/gemma-4-E4B-it",
        target_gguf_repo="bartowski/google_gemma-4-E4B-it-GGUF",
        target_family="Gemma 4 E4B IT",
        architecture="dense / per-layer embeddings",
        publish_folder="gemma-4-E4B-it-assistant-GGUF-ik",
    ),
    "26b-a4b": ModelSpec(
        key="26b-a4b",
        display_name="Gemma 4 26B-A4B IT Assistant",
        assistant_repo="google/gemma-4-26B-A4B-it-assistant",
        target_repo="google/gemma-4-26B-A4B-it",
        target_gguf_repo="bartowski/google_gemma-4-26B-A4B-it-GGUF",
        target_family="Gemma 4 26B-A4B IT",
        architecture="mixture-of-experts",
        publish_folder="gemma-4-26B-A4B-it-assistant-GGUF-ik",
    ),
    "31b": ModelSpec(
        key="31b",
        display_name="Gemma 4 31B IT Assistant",
        assistant_repo="google/gemma-4-31B-it-assistant",
        target_repo="google/gemma-4-31B-it",
        target_gguf_repo="bartowski/google_gemma-4-31B-it-GGUF",
        target_family="Gemma 4 31B IT",
        architecture="dense",
        publish_folder="gemma-4-31B-it-assistant-GGUF-ik",
    ),
}


def parse_models(value: str) -> tuple[str, ...]:
    normalized = value.strip().lower()
    if normalized in {"", "all", "*"}:
        return tuple(MODEL_REGISTRY)
    keys = tuple(dict.fromkeys(piece.strip().lower() for piece in normalized.split(",") if piece.strip()))
    unknown = [key for key in keys if key not in MODEL_REGISTRY]
    if unknown:
        raise ValueError(f"Unknown model key(s): {', '.join(unknown)}")
    return keys


def parse_formats(value: str) -> tuple[str, ...]:
    normalized = value.strip().lower()
    if normalized in {"", "all", "*"}:
        return tuple(FORMAT_LABELS)
    formats = tuple(dict.fromkeys(piece.strip().lower() for piece in normalized.split(",") if piece.strip()))
    unknown = [fmt for fmt in formats if fmt not in FORMAT_LABELS]
    if unknown:
        raise ValueError(f"Unsupported format(s): {', '.join(unknown)}")
    return formats
