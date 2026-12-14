"""All tunable settings of the pipeline, with the values used in the paper as defaults."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class PatternConfig(BaseModel):
    """Settings for every stage. Immutable once created; use ``model_copy(update=...)`` to change."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # ---- Stage 1: segmentation ----
    min_item_words: int = Field(120, ge=1, description="Items shorter than this are merged with the previous one.")
    max_item_words: int = Field(500, ge=2, description="Items longer than this are split at paragraph boundaries.")

    # ---- Stage 2: schema ----
    schema_sample_size: int = Field(20, ge=2, description="Items shown to the schema model.")
    schema_sample_words: int = Field(250, ge=20, description="Each sampled item is clipped to this many words.")
    min_features: int = Field(5, ge=2)
    max_features: int = Field(8, ge=2)
    show_titles_to_schema: bool = Field(
        False,
        description="Show item titles to the schema model. Off by default: titles can leak labels "
        "(e.g. step numbers) into the feature design.",
    )

    # ---- Stage 3: resource-bounded allocation ----
    context_tokens: int = Field(200_000, ge=1_000, description="C: context window of the profiling model.")
    safety: float = Field(0.5, gt=0, le=1, description="s: fraction of the context to use.")
    agent_overhead_tokens: int = Field(
        1_000, ge=0, description="Fixed instruction tokens per call besides the rubric (part of P)."
    )
    k_max: int = Field(8, ge=1, description="K_max: upper limit on items per profiling call.")
    w_max: int = Field(5, ge=1, description="W_max: maximum concurrent profiling calls (rate limit).")
    max_retries: int = Field(2, ge=0, description="Retries per batch and output mode.")
    chars_per_token: float = Field(4.0, gt=0, description="Token estimate: characters / this.")
    output_tokens_per_feature: int = Field(
        40, ge=1, description="Expected output tokens per feature per item (score + evidence)."
    )
    structured_modes: tuple[Literal["json_schema", "function_calling", "json"], ...] = Field(
        ("json_schema", "json"),
        min_length=1,
        description="Structured-output modes tried in order. 'json' = schema in the prompt, parsed locally "
        "(works with gateways that reject tool calls or response formats).",
    )

    # ---- Stage 4: profiling ----
    max_tags: int = Field(5, ge=0)
    require_verbatim_evidence: bool = Field(
        True,
        description="Reject a profile whose evidence phrase is not found in the item text "
        "(after whitespace/case normalisation), and retry.",
    )
    max_evidence_words: int = Field(12, ge=1)

    # ---- Stage 5: comparison ----
    rank_by: Literal["correlation", "cosine", "embeddings"] = Field(
        "correlation",
        description="Measure that ranks pairs. 'embeddings' needs an Embeddings object on the runnable.",
    )
    top_k: int = Field(15, ge=1, description="Number of top pairs to explain.")
    lack_max: float = Field(0.3, ge=0, le=1, description="tau: threshold of the shared-absence set L.")
    min_share_to_report: float = Field(0.05, ge=0, le=1, description="Hide cosine shares below this.")
    exclude_same_source: bool = False
    exclude_same_entity: bool = False
    device: Literal["auto", "cpu", "cuda"] = "auto"

    # ---- Stage 6: explanation ----
    write_report: bool = True

    seed: int = 42

    @model_validator(mode="after")
    def _check_ranges(self) -> PatternConfig:
        if self.min_item_words >= self.max_item_words:
            raise ValueError("min_item_words must be smaller than max_item_words")
        if self.min_features > self.max_features:
            raise ValueError("min_features must not exceed max_features")
        return self