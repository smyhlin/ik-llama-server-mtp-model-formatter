import pytest

from ik_mtp_formatter.models import MODEL_REGISTRY, parse_formats, parse_models
from ik_mtp_formatter.targets import normalize_quant, parse_target_quants


def test_official_family_contains_all_four_assistants_and_target_gguf_sources() -> None:
    assert tuple(MODEL_REGISTRY) == ("e2b", "e4b", "26b-a4b", "31b")
    assert MODEL_REGISTRY["31b"].assistant_repo == "google/gemma-4-31B-it-assistant"
    assert MODEL_REGISTRY["e4b"].target_gguf_repo == "bartowski/google_gemma-4-E4B-it-GGUF"


def test_parse_all_and_unique_selection() -> None:
    assert parse_models("all") == ("e2b", "e4b", "26b-a4b", "31b")
    assert parse_models("e4b,e4b,e2b") == ("e4b", "e2b")
    assert parse_formats("bf16,q8_0,bf16") == ("bf16", "q8_0")
    assert normalize_quant("bf16") == "BF16"


def test_target_quant_selection_is_independent_per_family() -> None:
    result = parse_target_quants("e2b=Q8_0,e4b=q5_k_m", ("e2b", "e4b"))
    assert result == {"e2b": "Q8_0", "e4b": "Q5_K_M"}


def test_reject_unknown_selection() -> None:
    with pytest.raises(ValueError):
        parse_models("e9000")
    with pytest.raises(ValueError):
        parse_formats("q4_magic")
    with pytest.raises(ValueError):
        parse_target_quants("e2b=Q4_K_M", ("e2b", "e4b"))
