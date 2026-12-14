import json

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from langchain_pattern import Item, PatternConfig, PatternFinder

CFG = PatternConfig(structured_modes=("json",), min_features=2, top_k=2, w_max=1, max_retries=0)
ITEMS = [
    Item(id="1", title="delete first", text="We delete the part or process entirely before anything else."),
    Item(id="2", title="delete again", text="Delete the part first; we remove it completely and never add it back."),
    Item(id="3", title="go fast", text="Speed matters most, so shorten the cycle time everywhere."),
]
SCHEMA_JSON = json.dumps({"features": [
    {"name": "subtraction", "description": "removing things", "anchor_0": "adds", "anchor_05": "some", "anchor_1": "removes"},
    {"name": "speed", "description": "urgency", "anchor_0": "slow", "anchor_05": "some", "anchor_1": "fast"},
]})


def _p(iid: str, sub: float, sub_ev: str, spd: float, spd_ev: str) -> dict:
    return {"item_id": iid, "subtraction": sub, "subtraction_evidence": sub_ev,
            "speed": spd, "speed_evidence": spd_ev, "tags": ["rules"]}


PROFILES_JSON = json.dumps({"profiles": [
    _p("1", 1.0, "delete the part or process", 0.1, "before anything else"),
    _p("2", 0.9, "Delete the part first", 0.0, "never add it back"),
    _p("3", 0.0, "Speed matters most", 1.0, "shorten the cycle time"),
]})
REPORT = "### [1] delete first vs [2] delete again\nBoth are about subtraction.\n\n## Overview\nDeletion recurs."


def _finder(**kw) -> PatternFinder:
    return PatternFinder(
        FakeListChatModel(responses=[SCHEMA_JSON, REPORT]),          # schema first, report last
        profiler_llm=FakeListChatModel(responses=[PROFILES_JSON]),
        config=CFG, **kw,
    )


async def test_full_pipeline() -> None:
    stages: list[str] = []
    result = await _finder(on_progress=lambda s, m: stages.append(s)).arun(items=ITEMS)
    assert result.schema_.names == ["subtraction", "speed"]
    assert [(p.a, p.b) for p in result.pairs] == [("1", "2"), ("1", "3")]   # tie at r = -1 broken by id order
    assert result.pairs[0].correlation == 1.0 or abs(result.pairs[0].correlation - 1.0) < 1e-9
    assert result.report == REPORT
    assert result.stats.llm_calls == 3 and result.stats.n_pairs == 3
    assert result.stats.n_unverified_profiles == 0
    assert {"schema", "profile", "compare", "explain"} <= set(stages)
    assert result.check().flagged_sentences == []
    assert result.to_records()[0]["title_a"] == "delete first"


def test_sync_run_and_override() -> None:
    result = _finder().run(items=ITEMS, top_k=1)
    assert len(result.pairs) == 1


async def test_checkpoint_resume_skips_schema_and_profiling(tmp_path) -> None:
    await _finder(checkpoint_dir=tmp_path).arun(items=ITEMS)
    # second run: only the report call; schema, items and profiles come from the checkpoint
    finder = PatternFinder(
        FakeListChatModel(responses=[REPORT]), profiler_llm=FakeListChatModel(responses=["unused"]),
        config=CFG, checkpoint_dir=tmp_path,
    )
    result = await finder.arun()
    assert result.stats.llm_calls == 1 and len(result.items) == 3


async def test_runnable_accepts_strings() -> None:
    runnable = _finder().as_runnable()
    result = await runnable.ainvoke([it.text for it in ITEMS])
    assert [it.id for it in result.items] == ["1", "2", "3"] and len(result.pairs) == 2


async def test_tool_returns_report_and_table() -> None:
    tool = _finder().as_tool()
    assert tool.name == "find_patterns"
    out = await tool.ainvoke({"texts": [it.text for it in ITEMS], "top_k": 1})
    assert out.startswith(REPORT) and "| 1 | 1 & 2 |" in out