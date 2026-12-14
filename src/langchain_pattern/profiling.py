"""Stage 4: parallel, schema-constrained profiling with evidence checking and checkpointing."""

from __future__ import annotations

import asyncio
import os
import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field, create_model

from langchain_pattern.allocate import Allocation, allocate
from langchain_pattern.checkpoint import CheckpointStore
from langchain_pattern.config import PatternConfig
from langchain_pattern.llm import CallCounter, StructuredOutputError, ainvoke_structured
from langchain_pattern.types import Item, ItemProfile, Schema

# --------------------------------------------------------------------------- evidence check
_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})
_EDGE = " \"'.,;:!?()[]-"


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_QUOTES).lower()
    return re.sub(r"\s+", " ", text).strip()


def evidence_found(evidence: str, item_text: str) -> bool:
    """True if the evidence (or each part of it around '...') occurs in the item text,
    ignoring case, whitespace, quote style and punctuation at the edges."""
    ev = _norm(evidence).strip(_EDGE)
    if not ev:
        return False
    hay = _norm(item_text)
    parts = [p.strip(_EDGE) for p in ev.split("...")]
    parts = [p for p in parts if p]
    return bool(parts) and all(p in hay for p in parts)


# --------------------------------------------------------------------------- output model
def build_output_model(schema: Schema, config: PatternConfig) -> type[BaseModel]:
    """Typed model for one batch: a profile per item with a score and evidence per feature."""
    fields: dict[str, Any] = {
        "item_id": (str, Field(description='The id attribute of the <item> tag.')),
    }
    for f in schema.features:
        fields[f.name] = (float, Field(ge=0.0, le=1.0, description=f.description))
        fields[f"{f.name}_evidence"] = (
            str,
            Field(description=f"{config.max_evidence_words} words or fewer copied EXACTLY from the item, "
                              f"supporting the {f.name} score."),
        )
    fields["tags"] = (list[str], Field(default_factory=list, description=f"Up to {config.max_tags} short lowercase tags."))
    one = create_model("ItemScores", **fields)
    return create_model("BatchScores", profiles=(list[one], Field(description="One entry per item.")))  # type: ignore[valid-type]


def profiling_system_prompt(schema: Schema, config: PatternConfig) -> str:
    return f"""You score texts on a fixed feature schema. Every score is a number from 0 to 1.

Feature schema (with what 0, 0.5 and 1 mean):
{schema.rubric()}

Rules:
1. Judge each item ONLY from its own text. Do not let other items in the batch influence it.
2. If an item starts with "Question:", the question is context: score the answer.
3. Use 0.5 only when the 0.5 anchor genuinely applies. If an item says little or nothing about a
   feature, score it near 0. Do not hedge with middle scores.
4. Evidence: for EVERY feature, copy {config.max_evidence_words} or fewer CONSECUTIVE words EXACTLY as
   they appear in that item (same words, same order). Never paraphrase or summarise. If the item says
   nothing about the feature, copy the words closest to it and score near 0.
5. Give up to {config.max_tags} short lowercase tags per item.
Return one profile per item, with item_id equal to the item's id."""


def _batch_text(batch: Sequence[Item]) -> str:
    return "\n\n".join(f'<item id="{it.id}">\n{it.text}\n</item>' for it in batch)


# --------------------------------------------------------------------------- one batch
@dataclass
class _Parsed:
    profile: ItemProfile
    bad_evidence: list[str]


def _parse(out: BaseModel, batch: Sequence[Item], schema: Schema, config: PatternConfig) -> dict[str, _Parsed]:
    by_id = {it.id: it for it in batch}
    parsed: dict[str, _Parsed] = {}
    for p in getattr(out, "profiles", []):
        d = p.model_dump()
        iid = str(d.get("item_id", "")).strip()
        if iid not in by_id:
            continue
        evidence = {f: str(d.get(f"{f}_evidence", "")) for f in schema.names}
        bad = [f for f in schema.names if not evidence_found(evidence[f], by_id[iid].text)]
        if not config.require_verbatim_evidence:
            bad = []
        tags = tuple(str(t).strip().lower() for t in d.get("tags", []) if str(t).strip())[: config.max_tags]
        profile = ItemProfile(
            item_id=iid,
            scores={f: float(d[f]) for f in schema.names},
            evidence=evidence,
            tags=tags,
            evidence_verified=not bad,
        )
        parsed[iid] = _Parsed(profile, bad)
    return parsed


async def _profile_batch(
    batch: Sequence[Item],
    schema: Schema,
    llm: BaseChatModel,
    system: str,
    out_model: type[BaseModel],
    config: PatternConfig,
    counter: CallCounter,
) -> dict[str, ItemProfile]:
    """Profile one batch; re-send only items whose evidence was not found, up to max_retries rounds."""
    done: dict[str, ItemProfile] = {}
    last: dict[str, ItemProfile] = {}
    todo = list(batch)
    feedback = ""
    for round_ in range(config.max_retries + 1):
        if not todo:
            break
        try:
            out = await ainvoke_structured(
                llm, out_model, system, feedback + _batch_text(todo),
                modes=config.structured_modes, retries=config.max_retries, counter=counter, stage="profile",
            )
        except StructuredOutputError:
            break
        parsed = _parse(out, todo, schema, config)
        retry: list[Item] = []
        notes: list[str] = []
        for it in todo:
            got = parsed.get(it.id)
            if got is None:
                retry.append(it)
            elif got.bad_evidence:
                last[it.id] = got.profile
                retry.append(it)
                notes.append(f"- item {it.id}: evidence not found in the item for {', '.join(got.bad_evidence)}")
            else:
                done[it.id] = got.profile
        todo = retry
        feedback = (
            "Some evidence in your previous answer was not copied exactly from the item. Copy consecutive "
            "words exactly as written.\n" + "\n".join(notes) + "\n\n"
            if notes else ""
        )
    # items that never passed the evidence check: keep the last profile, flagged as unverified
    for iid, prof in last.items():
        if iid not in done:
            done[iid] = prof.model_copy(update={"evidence_verified": False})
    return done


# --------------------------------------------------------------------------- all items
@dataclass
class ProfilingResult:
    profiles: dict[str, ItemProfile]
    allocation: Allocation
    missing: list[str]

    @property
    def n_unverified(self) -> int:
        return sum(not p.evidence_verified for p in self.profiles.values())


async def aprofile_items(
    items: Sequence[Item],
    schema: Schema,
    llm: BaseChatModel,
    config: PatternConfig | None = None,
    *,
    checkpoint: CheckpointStore | str | os.PathLike[str] | None = None,
    counter: CallCounter | None = None,
    on_batch: Callable[[int, int], None] | None = None,
) -> ProfilingResult:
    """Profile every item. Already-checkpointed items are skipped; finished batches are saved at once."""
    config = config or PatternConfig()
    counter = counter or CallCounter()
    store = CheckpointStore(checkpoint) if isinstance(checkpoint, (str, os.PathLike)) else checkpoint

    system = profiling_system_prompt(schema, config)
    out_model = build_output_model(schema, config)
    allocation = allocate(items, schema, system, config)

    profiles: dict[str, ItemProfile] = store.load_profiles(schema) if store else {}
    pending = [it for it in items if it.id not in profiles]
    batches = [pending[i : i + allocation.k] for i in range(0, len(pending), allocation.k)]
    gate = asyncio.Semaphore(allocation.w)
    lock = asyncio.Lock()
    finished = 0

    async def run(batch: Sequence[Item]) -> None:
        nonlocal finished
        async with gate:
            got = await _profile_batch(batch, schema, llm, system, out_model, config, counter)
        async with lock:
            profiles.update(got)
            if store:
                store.append_profiles(got.values())
            finished += 1
            if on_batch:
                on_batch(finished, len(batches))

    await asyncio.gather(*(run(b) for b in batches))

    # missing-item recovery: one item per call
    missing = [it for it in items if it.id not in profiles]
    if missing:
        await asyncio.gather(*(run([it]) for it in missing))
    still_missing = [it.id for it in items if it.id not in profiles]
    return ProfilingResult(profiles=profiles, allocation=allocation, missing=still_missing)
