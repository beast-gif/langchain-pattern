"""Stage 3: size profiling batches from the model's context budget.

    k = min(floor((C*s - P) / t_max), K_max),   B = ceil(N / k),   W = min(B, W_max)
    estimated tokens  T = sum(t_n) + B * P      (vs  sum(t_n) + N * P  with one call per item)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from langchain_pattern.config import PatternConfig
from langchain_pattern.types import Item, Schema


@dataclass(frozen=True)
class Allocation:
    k: int                      # items per call
    w: int                      # concurrent calls
    n_batches: int              # B
    prompt_tokens: int          # P
    t_max: int
    est_tokens: int             # T with batching
    est_tokens_per_item: int    # T with one call per item

    @property
    def savings(self) -> float:
        return self.est_tokens_per_item / self.est_tokens if self.est_tokens else 1.0


def estimate_tokens(text: str, config: PatternConfig) -> int:
    return math.ceil(len(text) / config.chars_per_token)


def item_cost(item: Item, schema: Schema, config: PatternConfig) -> int:
    """t_n: tokens of the item (plus its tag wrapper) and of its expected output."""
    return (
        estimate_tokens(item.text, config)
        + 15
        + schema.d * config.output_tokens_per_feature
        + 10 * config.max_tags
    )


def compute_allocation(item_costs: Sequence[int], prompt_tokens: int, config: PatternConfig) -> Allocation:
    """The sizing formula on its own (no items needed), so it can be checked by hand."""
    n = len(item_costs)
    if n == 0:
        raise ValueError("no items to allocate")
    t_max = max(item_costs)
    budget = config.context_tokens * config.safety - prompt_tokens
    k_budget = math.floor(budget / t_max)
    if k_budget < 1:
        raise ValueError(
            f"one item ({t_max} tokens) plus the prompt ({prompt_tokens}) does not fit in "
            f"{config.safety:.0%} of the {config.context_tokens}-token context; "
            "lower max_item_words or raise context_tokens/safety"
        )
    k = min(k_budget, config.k_max)
    b = math.ceil(n / k)
    w = min(b, config.w_max)
    total = sum(item_costs)
    return Allocation(
        k=k, w=w, n_batches=b, prompt_tokens=prompt_tokens, t_max=t_max,
        est_tokens=total + b * prompt_tokens, est_tokens_per_item=total + n * prompt_tokens,
    )


def allocate(items: Sequence[Item], schema: Schema, system_prompt: str, config: PatternConfig) -> Allocation:
    prompt_tokens = estimate_tokens(system_prompt, config) + config.agent_overhead_tokens
    return compute_allocation([item_cost(it, schema, config) for it in items], prompt_tokens, config)
