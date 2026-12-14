"""Stage 2: an LLM proposes an anchored feature schema, which is then frozen."""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Sequence

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from langchain_pattern.config import PatternConfig
from langchain_pattern.llm import CallCounter, ainvoke_structured
from langchain_pattern.types import FeatureSpec, Item, Schema, normalize_feature_name

SCHEMA_SYSTEM = """You design an interpretable feature schema for comparing short texts.

Each feature is a property that every text can be scored on from 0 to 1. Rules:
1. Every feature must apply to EVERY text (each text gets a meaningful score).
2. Every feature must VARY across texts: some texts score low, some high.
3. Features must not overlap: two features must not measure the same thing.
4. Features describe the CONTENT of a text (what the idea is and how it works), never the speaker,
   the source, the length or the writing style.
5. Give each feature a snake_case name, a one-sentence description, and three concrete anchors that
   say what a score of 0, of 0.5 and of 1 means. Anchors must be specific enough that two readers
   would give the same score."""


class _FeatureOut(BaseModel):
    name: str = Field(description="snake_case name")
    description: str = Field(description="one sentence")
    anchor_0: str = Field(description="what a score of 0 means")
    anchor_05: str = Field(description="what a score of 0.5 means")
    anchor_1: str = Field(description="what a score of 1 means")


class _SchemaOut(BaseModel):
    features: list[_FeatureOut]


def clip_words(text: str, n: int) -> str:
    w = text.split()
    return " ".join(w[:n]) + (" ..." if len(w) > n else "")


def sample_items(items: Sequence[Item], config: PatternConfig) -> list[Item]:
    """Up to ``schema_sample_size`` items, taken round-robin across entities so none dominates."""
    rng = random.Random(config.seed)
    groups: dict[str, list[Item]] = defaultdict(list)
    for it in items:
        groups[it.entity or ""].append(it)
    for g in groups.values():
        rng.shuffle(g)
    order = sorted(groups)
    sample: list[Item] = []
    while len(sample) < min(config.schema_sample_size, len(items)):
        for key in order:
            if groups[key] and len(sample) < config.schema_sample_size:
                sample.append(groups[key].pop())
    return sample


def _sample_text(sample: Sequence[Item], config: PatternConfig) -> str:
    blocks = []
    for it in sample:
        head = f"[{it.id}]"
        if config.show_titles_to_schema and it.title:
            head += f" {it.title}"
        blocks.append(f"{head}\n{clip_words(it.text, config.schema_sample_words)}")
    return "\n\n".join(blocks)


async def agenerate_schema(
    items: Sequence[Item],
    llm: BaseChatModel,
    config: PatternConfig | None = None,
    *,
    guidance: str | None = None,
    counter: CallCounter | None = None,
) -> Schema:
    """Ask the model for a schema and freeze it.

    ``guidance`` is optional extra instruction, e.g. "focus on how each decision is justified".
    """
    config = config or PatternConfig()
    if len(items) < 2:
        raise ValueError("need at least 2 items to design a schema")
    sample = sample_items(items, config)
    user = (
        f"Propose between {config.min_features} and {config.max_features} features for comparing "
        f"texts like the following {len(sample)} samples.\n"
        + (f"\nAdditional guidance: {guidance}\n" if guidance else "")
        + "\nSamples:\n\n"
        + _sample_text(sample, config)
    )
    out = await ainvoke_structured(
        llm, _SchemaOut, SCHEMA_SYSTEM, user,
        modes=config.structured_modes, retries=config.max_retries, counter=counter, stage="schema",
    )
    feats: list[FeatureSpec] = []
    seen: set[str] = set()
    for f in out.features:
        name = normalize_feature_name(f.name)
        if name in seen:
            continue
        seen.add(name)
        feats.append(FeatureSpec(**{**f.model_dump(), "name": name}))
    feats = feats[: config.max_features]
    if len(feats) < 2:
        raise ValueError(f"the model proposed only {len(feats)} usable feature(s)")
    return Schema(features=tuple(feats))


def save_schema(schema: Schema) -> str:
    return schema.model_dump_json(indent=2)


def load_schema(text: str) -> Schema:
    return Schema.model_validate_json(text)