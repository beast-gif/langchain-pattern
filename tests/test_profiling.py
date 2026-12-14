import json

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from langchain_pattern import FeatureSpec, Item, PatternConfig, Schema
from langchain_pattern.allocate import compute_allocation
from langchain_pattern.checkpoint import CheckpointStore
from langchain_pattern.llm import CallCounter, extract_json
from langchain_pattern.profiling import aprofile_items, evidence_found
from langchain_pattern.schema_gen import agenerate_schema

# 'json' mode only: the fake model returns plain text that we parse
CFG = PatternConfig(structured_modes=("json",), max_retries=1, min_features=2, w_max=1)


def _spec(name: str) -> FeatureSpec:
    return FeatureSpec(name=name, description=f"{name} desc", anchor_0="none", anchor_05="some", anchor_1="all")


SCHEMA = Schema(features=(_spec("subtraction"), _spec("speed")))
ITEMS = [
    Item(id="1", text="First we delete the part or process entirely, then we move fast."),
    Item(id="2", text="Speed matters most: shorten the cycle time of every step."),
]


def _profile(iid: str, sub: float, sub_ev: str, spd: float, spd_ev: str) -> dict:
    return {"item_id": iid, "subtraction": sub, "subtraction_evidence": sub_ev,
            "speed": spd, "speed_evidence": spd_ev, "tags": ["Rules"]}


GOOD = json.dumps({"profiles": [
    _profile("1", 1.0, "delete the part or process", 0.4, "then we move fast"),
    _profile("2", 0.0, "Speed matters most", 1.0, "shorten the cycle time"),
]})


# ---------------------------------------------------------------- evidence check
@pytest.mark.parametrize(
    ("evidence", "ok"),
    [
        ("delete the part or process", True),
        ("Delete the  part or process.", True),          # case, spacing, end punctuation
        ("delete the part ... entirely", True),          # parts around '...'
        ("removing unnecessary parts", False),           # paraphrase
        ("", False),
    ],
)
def test_evidence_found(evidence: str, ok: bool) -> None:
    assert evidence_found(evidence, ITEMS[0].text) is ok


def test_extract_json_with_fences() -> None:
    assert extract_json('Sure!\n```json\n{"a": [1, 2]}\n```') == {"a": [1, 2]}


# ---------------------------------------------------------------- allocation (paper's numbers)
def test_allocation_matches_paper() -> None:
    costs = [1459] + [604] * 35 + [603] * 2          # N = 38, sum = 23,805, t_max = 1,459
    a = compute_allocation(costs, prompt_tokens=6897, config=PatternConfig())
    assert (a.k, a.n_batches, a.w) == (8, 5, 5)
    assert a.est_tokens == 58_290
    assert a.est_tokens_per_item == 285_891


def test_allocation_rejects_item_too_large() -> None:
    with pytest.raises(ValueError):
        compute_allocation([150_000], prompt_tokens=1000, config=PatternConfig())


# ---------------------------------------------------------------- schema generation
async def test_schema_generation_normalises_and_dedupes() -> None:
    reply = json.dumps({"features": [
        {"name": "Speed & Urgency", "description": "d", "anchor_0": "a", "anchor_05": "b", "anchor_1": "c"},
        {"name": "speed_urgency", "description": "dup", "anchor_0": "a", "anchor_05": "b", "anchor_1": "c"},
        {"name": "subtraction", "description": "d", "anchor_0": "a", "anchor_05": "b", "anchor_1": "c"},
    ]})
    schema = await agenerate_schema(ITEMS, FakeListChatModel(responses=[reply]), CFG)
    assert schema.names == ["speed_urgency", "subtraction"]


# ---------------------------------------------------------------- profiling
async def test_profiling_and_checkpoint_resume(tmp_path) -> None:
    counter = CallCounter()
    store = CheckpointStore(tmp_path)
    res = await aprofile_items(ITEMS, SCHEMA, FakeListChatModel(responses=[GOOD]), CFG,
                               checkpoint=store, counter=counter)
    assert set(res.profiles) == {"1", "2"} and res.n_unverified == 0 and not res.missing
    assert res.profiles["1"].vector(SCHEMA) == [1.0, 0.4]
    assert res.profiles["1"].tags == ("rules",)
    assert counter.calls == 1

    # second run: everything comes from the checkpoint, no model call
    counter2 = CallCounter()
    res2 = await aprofile_items(ITEMS, SCHEMA, FakeListChatModel(responses=["unused"]), CFG,
                                checkpoint=store, counter=counter2)
    assert set(res2.profiles) == {"1", "2"} and counter2.calls == 0


async def test_paraphrased_evidence_is_retried() -> None:
    bad = json.dumps({"profiles": [
        _profile("1", 1.0, "removing unnecessary parts", 0.4, "then we move fast"),   # paraphrase
        _profile("2", 0.0, "Speed matters most", 1.0, "shorten the cycle time"),
    ]})
    fixed = json.dumps({"profiles": [_profile("1", 1.0, "delete the part or process", 0.4, "then we move fast")]})
    counter = CallCounter()
    res = await aprofile_items(ITEMS, SCHEMA, FakeListChatModel(responses=[bad, fixed]), CFG, counter=counter)
    assert res.profiles["1"].evidence_verified and res.profiles["1"].evidence["subtraction"] == "delete the part or process"
    assert counter.calls == 2


async def test_unverified_after_retries_is_kept_and_flagged() -> None:
    bad = json.dumps({"profiles": [
        _profile("1", 1.0, "removing unnecessary parts", 0.4, "then we move fast"),
        _profile("2", 0.0, "Speed matters most", 1.0, "shorten the cycle time"),
    ]})
    cfg = CFG.model_copy(update={"max_retries": 0})
    res = await aprofile_items(ITEMS, SCHEMA, FakeListChatModel(responses=[bad]), cfg)
    assert res.n_unverified == 1 and not res.profiles["1"].evidence_verified
    assert res.profiles["2"].evidence_verified