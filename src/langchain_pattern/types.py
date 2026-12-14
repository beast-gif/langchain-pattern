"""Data types shared by all stages of the pipeline.

Notation follows the paper: items t_n, frozen schema F = (f_1, ..., f_d), profiles x_n in [0, 1]^d.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_SNAKE = re.compile(r"^[a-z][a-z0-9_]*$")


def normalize_feature_name(name: str) -> str:
    """'Speed & Urgency ' -> 'speed_urgency'."""
    s = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    if not s or not s[0].isalpha():
        s = f"f_{s}"
    return s


# --------------------------------------------------------------------------- Stage 1
class Item(BaseModel):
    """One idea-level unit of text (t_n)."""

    model_config = ConfigDict(frozen=True)

    id: str
    text: str = Field(min_length=1)
    title: str | None = None
    source: str | None = None
    entity: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def n_words(self) -> int:
        return len(self.text.split())


# --------------------------------------------------------------------------- Stage 2
class FeatureSpec(BaseModel):
    """One interpretable feature with anchors that define the scores 0, 0.5 and 1."""

    model_config = ConfigDict(frozen=True)

    name: str
    description: str
    anchor_0: str
    anchor_05: str
    anchor_1: str

    @field_validator("name")
    @classmethod
    def _snake_case(cls, v: str) -> str:
        v = normalize_feature_name(v)
        if not _SNAKE.match(v):
            raise ValueError(f"invalid feature name: {v!r}")
        return v


class Schema(BaseModel):
    """The frozen feature schema. Its feature order defines every profile vector."""

    model_config = ConfigDict(frozen=True)

    features: tuple[FeatureSpec, ...]

    @model_validator(mode="after")
    def _unique(self) -> Schema:
        names = [f.name for f in self.features]
        if len(names) < 2:
            raise ValueError("a schema needs at least 2 features")
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate feature names: {names}")
        return self

    @property
    def names(self) -> list[str]:
        return [f.name for f in self.features]

    @property
    def d(self) -> int:
        return len(self.features)

    def rubric(self) -> str:
        """Plain-text rubric given to the profiling and explanation models."""
        lines = []
        for f in self.features:
            lines.append(
                f"- {f.name}: {f.description}\n"
                f"    0 = {f.anchor_0}\n    0.5 = {f.anchor_05}\n    1 = {f.anchor_1}"
            )
        return "\n".join(lines)


# --------------------------------------------------------------------------- Stage 4
class ItemProfile(BaseModel):
    """Scores x_n in [0, 1]^d with one evidence phrase per score."""

    model_config = ConfigDict(frozen=True)

    item_id: str
    scores: dict[str, float]
    evidence: dict[str, str]
    tags: tuple[str, ...] = ()
    evidence_verified: bool = Field(
        True, description="False if some evidence phrase was not found in the item after all retries."
    )

    @field_validator("scores")
    @classmethod
    def _in_unit_interval(cls, v: dict[str, float]) -> dict[str, float]:
        for k, s in v.items():
            if not 0.0 <= s <= 1.0:
                raise ValueError(f"score for {k!r} is {s}, outside [0, 1]")
        return v

    def vector(self, schema: Schema) -> list[float]:
        """x_n in the schema's frozen order (never in the order the model wrote the keys)."""
        missing = [f for f in schema.names if f not in self.scores]
        if missing:
            raise KeyError(f"profile {self.item_id!r} lacks features {missing}")
        return [float(self.scores[f]) for f in schema.names]


# --------------------------------------------------------------------------- Stage 5
class PairExplanation(BaseModel):
    """Everything Stage 5 computes for one ranked pair (a, b)."""

    model_config = ConfigDict(frozen=True)

    a: str
    b: str
    rank: int = Field(ge=1)
    rank_score: float = Field(description="Score of the ranking measure (r, cos or embedding cosine).")
    correlation: float = Field(description="Pearson r of the two profiles.")
    cosine: float
    shares: dict[str, float] = Field(description="Cosine shares s_i = a_i b_i / sum_j a_j b_j.")
    both_lack: tuple[str, ...] = Field(description="Shared-absence set L, ordered by (a_i - mean_a)(b_i - mean_b).")
    rho_l: float | None = Field(description="Share of r's numerator that comes from L (None if r's numerator is 0).")
    main_difference: str
    difference: float = Field(description="|a_i - b_i| for the main-difference feature.")
    tag_jaccard: float = Field(ge=0, le=1)
    common_tags: tuple[str, ...] = ()


# --------------------------------------------------------------------------- Run
class RunStats(BaseModel):
    n_items: int
    n_pairs: int
    batch_size_k: int
    concurrency_w: int
    n_batches: int
    llm_calls: int
    est_profile_tokens: int
    n_unverified_profiles: int = 0


class PatternResult(BaseModel):
    """Output of a full run."""

    schema_: Schema = Field(alias="schema")
    items: tuple[Item, ...]
    profiles: dict[str, ItemProfile]
    pairs: tuple[PairExplanation, ...]
    report: str | None = None
    stats: RunStats

    model_config = ConfigDict(populate_by_name=True)

    def to_records(self) -> list[dict[str, Any]]:
        """One dict per ranked pair, e.g. for ``pandas.DataFrame(result.to_records())``."""
        titles = {it.id: it.title for it in self.items}
        rows = []
        for p in self.pairs:
            rows.append({
                "rank": p.rank, "a": p.a, "b": p.b,
                "title_a": titles.get(p.a), "title_b": titles.get(p.b),
                "rank_score": p.rank_score, "correlation": p.correlation, "cosine": p.cosine,
                "shared_features": ", ".join(f"{f} {s:.0%}" for f, s in p.shares.items() if s >= 0.05),
                "both_lack": ", ".join(p.both_lack), "rho_l": p.rho_l,
                "main_difference": p.main_difference, "tag_jaccard": p.tag_jaccard,
            })
        return rows

    def check(self) -> Any:
        """Faithfulness checks of the report (returns a FaithfulnessReport; ``.summary()`` for text)."""
        from langchain_pattern.explain import check_report  # local import: explain imports this module

        return check_report(self.report or "", self.pairs, self.profiles, self.items, self.schema_)