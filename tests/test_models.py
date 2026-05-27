import pytest

from ik_mtp_formatter.models import MODEL_REGISTRY, parse_formats, parse_models


def test_official_family_contains_all_four_assistants() -> None:
    assert tuple(MODEL_REGISTRY) == ("e2b", "e4b", "26b-a4b", "31b")
    assert MODEL_REGISTRY["31b"].assistant_repo == "google/gemma-4-31B-it-assistant"


def test_parse_all_and_unique_selection() -> None:
    assert parse_models("all") == ("e2b", "e4b", "26b-a4b", "31b")
    assert parse_models("e4b,e4b,e2b") == ("e4b", "e2b")
    assert parse_formats("bf16,q8_0,bf16") == ("bf16", "q8_0")


def test_reject_unknown_selection() -> None:
    with pytest.raises(ValueError):
        parse_models("e9000")
    with pytest.raises(ValueError):
        parse_formats("q4_magic")
