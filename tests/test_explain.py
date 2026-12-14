from langchain_core.language_models.fake_chat_models import FakeListChatModel

from langchain_pattern import FeatureSpec, Item, ItemProfile, PatternConfig, Schema
from langchain_pattern.compare import compare
from langchain_pattern.explain import aexplain, build_explainer_input, check_report

NAMES = ["subtraction", "questioning", "speed", "first_principles", "actionable"]
SCHEMA = Schema(features=tuple(
    FeatureSpec(name=n, description="d", anchor_0="0", anchor_05="m", anchor_1="1") for n in NAMES
))
ITEMS = [
    Item(id="a", title="Step 2: delete the part", source="s1",
         text="We delete the part or process entirely. Question every requirement first."),
    Item(id="b", title="Step 2: delete", source="s2",
         text="Remove it entirely; the requirements are always dumb. Then act."),
]
EV_A = {"subtraction": "delete the part or process", "questioning": "Question every requirement",
        "speed": "We delete", "first_principles": "the part", "actionable": "entirely"}
EV_B = {"subtraction": "Remove it entirely", "questioning": "the requirements are always dumb",
        "speed": "Then act", "first_principles": "always", "actionable": "a paraphrase not in the text"}
PROFILES = {
    "a": ItemProfile(item_id="a", scores=dict(zip(NAMES, [1.0, 0.8, 0.0, 0.2, 1.0])), evidence=EV_A,
                     tags=("delete",)),
    "b": ItemProfile(item_id="b", scores=dict(zip(NAMES, [1.0, 0.6, 0.0, 0.1, 0.9])), evidence=EV_B,
                     tags=("delete",), evidence_verified=False),
}
CFG = PatternConfig(top_k=1)
PAIRS = compare(ITEMS, PROFILES, SCHEMA, CFG)


def test_explainer_input_contains_computed_values() -> None:
    text = build_explainer_input(PAIRS, PROFILES, ITEMS, SCHEMA, CFG)
    assert "### [a] Step 2: delete the part (source s1)  vs  [b] Step 2: delete (source s2)" in text
    assert "correlation = 0.984" in text and "cosine = 0.993" in text
    assert "shared features: subtraction 42%, actionable 38%, questioning 20%" in text
    assert "both lack: speed (A = 0.00, B = 0.00), first_principles (A = 0.20, B = 0.10)" in text
    assert "share of r from both-lack = 57%" in text
    assert "- main difference: questioning: A = 0.80" in text


async def test_aexplain_returns_model_text() -> None:
    report = await aexplain(PAIRS, PROFILES, ITEMS, SCHEMA, FakeListChatModel(responses=["# Report"]), CFG)
    assert report == "# Report"


GOOD = """### [a] Step 2: delete the part vs [b] Step 2: delete
Both items are about removing parts: subtraction takes 42% and actionable 38% of the similarity
(correlation 0.984, cosine 0.993). Neither is about speed, and both lack first principles.
The main difference is questioning (0.80 vs 0.60).

## Overview
Pair 1 is about deletion."""


def test_check_report_passes_faithful_report() -> None:
    rep = check_report(GOOD, PAIRS, PROFILES, ITEMS, SCHEMA)
    assert rep.n_numbers == 6 and rep.n_matched == 6 and not rep.unmatched
    assert rep.flagged_sentences == []


def test_check_report_flags_wrong_number_and_lacked_feature_called_shared() -> None:
    bad = GOOD.replace("correlation 0.984", "correlation 0.95") + "\n### [a] x vs [b] y\nBoth share a focus on speed."
    rep = check_report(bad, PAIRS, PROFILES, ITEMS, SCHEMA)
    assert [n for n, _ in rep.unmatched] == ["0.95"]
    assert rep.flagged_sentences == [("speed", "Both share a focus on speed.")]


def test_evidence_counts() -> None:
    rep = check_report(GOOD, PAIRS, PROFILES, ITEMS, SCHEMA)
    assert (rep.evidence_total, rep.evidence_verbatim, rep.unverified_profiles) == (10, 9, 1)
    assert "9/10" in rep.summary()