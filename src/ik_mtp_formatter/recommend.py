from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping

from .hardware import HardwareProfile
from .models import MODEL_REGISTRY
from .targets import TargetQuantSelection, fetch_target_catalogue

_MIB = 1024 * 1024
_ASSISTANT_RESERVE_MIB = {"e2b": 1024, "e4b": 1536, "26b-a4b": 3072, "31b": 3072}
_POLICY_MODELS = {
    "quality": ("31b", "26b-a4b", "e4b", "e2b"),
    "balanced": ("26b-a4b", "31b", "e4b", "e2b"),
    "speed": ("e4b", "e2b", "26b-a4b", "31b"),
}
_POLICY_QUANTS = {
    "quality": ("Q8_0", "Q6_K_L", "Q6_K", "Q5_K_L", "Q5_K_M", "Q4_K_L", "Q4_K_M", "IQ4_XS", "IQ3_M"),
    "balanced": ("Q5_K_M", "Q4_K_M", "Q5_K_S", "Q4_K_S", "IQ4_XS", "IQ3_M", "Q3_K_M"),
    "speed": ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "IQ4_XS"),
}


@dataclass(frozen=True, slots=True)
class ModelRecommendation:
    model_key: str
    target_quant: str
    target_size_mib: int | None
    estimated_budget_mib: int | None
    full_gpu_fit: bool
    reason: str

    def as_json(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RecommendationSet:
    policy: str
    gpu_name: str | None
    gpu_vram_mib: int | None
    recommended_model: str
    target_quants: dict[str, str]
    recommendations: tuple[ModelRecommendation, ...]

    def as_json(self) -> dict[str, object]:
        return {
            "policy": self.policy,
            "gpu_name": self.gpu_name,
            "gpu_vram_mib": self.gpu_vram_mib,
            "recommended_model": self.recommended_model,
            "target_quants": self.target_quants,
            "recommendations": [item.as_json() for item in self.recommendations],
        }


def _budget(profile: HardwareProfile, key: str) -> int | None:
    gpu = profile.primary_gpu
    if not gpu:
        return None
    # Avoid filling VRAM to 100%: hold space for KV cache, runtime workspaces and MTP drafter.
    # Use live free VRAM when available; desktop/display workloads can occupy several GiB on WSL GPUs.
    available_mib = gpu.available_memory_mib
    return max(0, int(available_mib * 0.95) - 2048 - _ASSISTANT_RESERVE_MIB[key])


def _choose_quant(
    key: str,
    catalogue: Mapping[str, TargetQuantSelection],
    profile: HardwareProfile,
    policy: str,
) -> ModelRecommendation:
    budget_mib = _budget(profile, key)
    ordered = _POLICY_QUANTS[policy]
    choices = [catalogue[q] for q in ordered if q in catalogue]
    if not choices:
        choices = list(catalogue.values())
    if not choices:
        return ModelRecommendation(key, "Q4_K_M", None, budget_mib, False, "No live catalogue was available.")
    measurable = [choice for choice in choices if choice.total_size_bytes is not None]
    if budget_mib is not None and measurable:
        for choice in choices:
            size_mib = int((choice.total_size_bytes or 0) / _MIB) if choice.total_size_bytes else None
            if size_mib is not None and size_mib <= budget_mib:
                return ModelRecommendation(
                    key,
                    choice.quant,
                    size_mib,
                    budget_mib,
                    True,
                    "Selected the highest-preference quant fitting the conservative currently-available GPU VRAM budget.",
                )
        smallest = min(measurable, key=lambda item: item.total_size_bytes or 0)
        size_mib = int((smallest.total_size_bytes or 0) / _MIB)
        return ModelRecommendation(
            key,
            smallest.quant,
            size_mib,
            budget_mib,
            False,
            "Even the smallest listed target exceeds the conservative full-GPU budget; use hybrid offload.",
        )
    preferred = choices[0]
    return ModelRecommendation(
        key,
        preferred.quant,
        int(preferred.total_size_bytes / _MIB) if preferred.total_size_bytes else None,
        budget_mib,
        bool(profile.primary_gpu),
        "File sizes were unavailable; selected the policy default and requires load validation.",
    )


def recommend_models(
    profile: HardwareProfile,
    *,
    policy: str = "balanced",
    revision: str = "main",
    token: str | None = None,
    catalogues: Mapping[str, Mapping[str, TargetQuantSelection]] | None = None,
) -> RecommendationSet:
    if policy not in _POLICY_MODELS:
        raise ValueError(f"Unknown recommendation policy: {policy}. Use quality, balanced, or speed.")
    recommendations: list[ModelRecommendation] = []
    for key in MODEL_REGISTRY:
        if catalogues and key in catalogues:
            catalogue = catalogues[key]
        else:
            catalogue, _ = fetch_target_catalogue(MODEL_REGISTRY[key], revision=revision, token=token)
        recommendations.append(_choose_quant(key, catalogue, profile, policy))
    by_key = {item.model_key: item for item in recommendations}
    primary = next(
        (key for key in _POLICY_MODELS[policy] if by_key[key].full_gpu_fit),
        _POLICY_MODELS[policy][-1],
    )
    gpu = profile.primary_gpu
    return RecommendationSet(
        policy=policy,
        gpu_name=gpu.name if gpu else None,
        gpu_vram_mib=gpu.memory_mib if gpu else None,
        recommended_model=primary,
        target_quants={item.model_key: item.target_quant for item in recommendations},
        recommendations=tuple(recommendations),
    )
