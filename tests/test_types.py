import pytest
from pydantic import ValidationError

from langchain_pattern import PatternConfig, FeatureSpec, ItemProfile, Schema


def _spec(name: str) -> FeatureSpec:
    return FeatureSpec(name=name, description="d", anchor_0="none", anchor_05="some", anchor_1="all")


def test_feature_name_is_normalised() -> None:
    assert _spec("Speed & Urgency ").name == "speed_urgency"


def test_schema_rejects_duplicates() -> None:
    with pytest.raises(ValidationError):
        Schema(features=(_spec("speed"), _spec("Speed")))


def test_vector_uses_frozen_order() -> None:
    # Section III-D of the paper: keys written in another order must not change the vector.
    schema = Schema(features=tuple(_spec(n) for n in ["physical", "outdoors", "social", "creative"]))
    prof = ItemProfile(
        item_id="1",
        scores={"social": 0.8, "physical": 0.9, "creative": 0.1, "outdoors": 1.0},
        evidence={},
    )
    assert prof.vector(schema) == [0.9, 1.0, 0.8, 0.1]


def test_vector_reports_missing_feature() -> None:
    schema = Schema(features=(_spec("a"), _spec("b")))
    with pytest.raises(KeyError):
        ItemProfile(item_id="1", scores={"a": 0.5}, evidence={}).vector(schema)


def test_scores_must_be_in_unit_interval() -> None:
    with pytest.raises(ValidationError):
        ItemProfile(item_id="1", scores={"a": 1.2}, evidence={})


def test_config_defaults_match_paper() -> None:
    c = PatternConfig()
    assert (c.safety, c.k_max, c.w_max, c.lack_max, c.top_k) == (0.5, 8, 5, 0.3, 15)


def test_config_rejects_bad_word_range() -> None:
    with pytest.raises(ValidationError):
        PatternConfig(min_item_words=600, max_item_words=500)
