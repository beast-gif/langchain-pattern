"""Stage 5: deterministic comparison (no LLM).

Ranking measure (config.rank_by):
    correlation  r = <a~, b~> / (|a~| |b~|),  x~ = x - mean(x)        (default)
    cosine       <a, b> / (|a| |b|)
    embeddings   cosine between vectors from any LangChain Embeddings model

Explanation of every ranked pair, always from the profiles:
    cosine shares     s_i = a_i b_i / sum_j a_j b_j
    shared absence    L = {i : a_i <= tau, b_i <= tau, a_i < mean(a), b_i < mean(b)}
    rho_L             sum_{i in L} a~_i b~_i / sum_i a~_i b~_i
    main difference   argmax_i |a_i - b_i|
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from langchain_core.embeddings import Embeddings

from langchain_pattern.config import PatternConfig
from langchain_pattern.types import Item, ItemProfile, PairExplanation, Schema

_EPS = 1e-12


# --------------------------------------------------------------------------- matrices
def profile_matrix(
    items: Sequence[Item], profiles: dict[str, ItemProfile], schema: Schema
) -> tuple[list[Item], np.ndarray]:
    """Items that have a profile, in input order, and their profiles as rows of X (frozen feature order)."""
    kept = [it for it in items if it.id in profiles]
    if not kept:
        return [], np.zeros((0, schema.d))
    x = np.array([profiles[it.id].vector(schema) for it in kept], dtype=np.float64)
    return kept, x


def normalize_rows(v: np.ndarray) -> np.ndarray:
    """Rows divided by their norm; zero rows stay zero (so they score 0 with everything)."""
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return np.where(n > _EPS, v / np.maximum(n, _EPS), 0.0)


def center_rows(x: np.ndarray) -> np.ndarray:
    return x - x.mean(axis=1, keepdims=True)


def cosine_matrix(x: np.ndarray) -> np.ndarray:
    v = normalize_rows(x)
    return v @ v.T


def correlation_matrix(x: np.ndarray) -> np.ndarray:
    v = normalize_rows(center_rows(x))
    return v @ v.T


def ranking_vectors(
    x: np.ndarray, rank_by: Literal["correlation", "cosine", "embeddings"], embedding_vectors: np.ndarray | None
) -> np.ndarray:
    """Unit vectors V such that the ranking score of (a, b) is V[a] . V[b]."""
    if rank_by == "correlation":
        return normalize_rows(center_rows(x))
    if rank_by == "cosine":
        return normalize_rows(x)
    if embedding_vectors is None:
        raise ValueError("rank_by='embeddings' needs embedding vectors (pass embeddings=... to acompare)")
    if len(embedding_vectors) != len(x):
        raise ValueError("one embedding vector per profiled item is required")
    return normalize_rows(np.asarray(embedding_vectors, dtype=np.float64))


# --------------------------------------------------------------------------- top-K pairs
def _group_ids(values: Sequence[str | None]) -> np.ndarray:
    """Integer group per item; items without a value get their own unique group (never masked)."""
    mapping: dict[str, int] = {}
    out = np.empty(len(values), dtype=np.int64)
    for i, v in enumerate(values):
        if v is None:
            out[i] = -(i + 1)
        else:
            out[i] = mapping.setdefault(v, len(mapping))
    return out


def top_k_pairs(
    v: np.ndarray,
    k: int,
    *,
    exclude_groups: Sequence[np.ndarray] = (),
    block_size: int = 1024,
) -> list[tuple[int, int, float]]:
    """The k highest-scoring pairs (a < b) of v @ v.T, computed in row blocks (memory O(block_size * N)).

    ``exclude_groups``: arrays of group ids; pairs in the same group of any array are skipped.
    Ties are broken by (a, b) so results are reproducible.
    """
    n = len(v)
    cols = np.arange(n)
    best_s = np.empty(0)
    best_a = np.empty(0, dtype=np.int64)
    best_b = np.empty(0, dtype=np.int64)
    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        rows = np.arange(start, stop)
        s = v[start:stop] @ v.T                                    # (m, N)
        valid = cols[None, :] > rows[:, None]                      # upper triangle only
        for g in exclude_groups:
            valid &= g[rows][:, None] != g[None, :]
        s = np.where(valid, s, -np.inf)
        flat = s.ravel()
        n_valid = int(np.isfinite(flat).sum())
        if n_valid == 0:
            continue
        take = min(k, n_valid)
        idx = np.argpartition(-flat, take - 1)[:take] if take < flat.size else np.arange(flat.size)
        idx = idx[np.isfinite(flat[idx])]
        best_s = np.concatenate([best_s, flat[idx]])
        best_a = np.concatenate([best_a, rows[idx // n]])
        best_b = np.concatenate([best_b, idx % n])
        if len(best_s) > k:  # keep the running top-k (ties: smaller (a, b) first)
            order = np.lexsort((best_b, best_a, -best_s))[:k]
            best_s, best_a, best_b = best_s[order], best_a[order], best_b[order]
    order = np.lexsort((best_b, best_a, -best_s))[:k]
    return [(int(best_a[i]), int(best_b[i]), float(best_s[i])) for i in order]


# --------------------------------------------------------------------------- one pair
def explain_vectors(
    a: np.ndarray, b: np.ndarray, schema: Schema, tau: float
) -> dict[str, object]:
    """Correlation, cosine, cosine shares, shared-absence set L, rho_L and main difference of two profiles."""
    names = schema.names
    ca, cb = a - a.mean(), b - b.mean()
    terms = ca * cb
    num = float(terms.sum())
    den = float(np.linalg.norm(ca) * np.linalg.norm(cb))
    r = num / den if den > _EPS else 0.0

    prod = a * b
    dot = float(prod.sum())
    nab = float(np.linalg.norm(a) * np.linalg.norm(b))
    cos = dot / nab if nab > _EPS else 0.0
    shares = prod / dot if dot > _EPS else np.zeros_like(prod)

    in_l = (a <= tau) & (b <= tau) & (ca < 0) & (cb < 0)
    l_idx = [int(i) for i in np.where(in_l)[0]]
    l_idx.sort(key=lambda i: (-terms[i], i))
    rho_l = float(terms[in_l].sum()) / num if abs(num) > _EPS else None

    diff = np.abs(a - b)
    j = int(np.argmax(diff))
    order = sorted(range(len(names)), key=lambda i: (-shares[i], i))
    return {
        "correlation": r,
        "cosine": cos,
        "shares": {names[i]: float(shares[i]) for i in order},
        "both_lack": tuple(names[i] for i in l_idx),
        "rho_l": rho_l,
        "main_difference": names[j],
        "difference": float(diff[j]),
    }


def _tags(p: ItemProfile) -> set[str]:
    return {t.strip().lower() for t in p.tags if t.strip()}


def explain_pair(
    a: ItemProfile, b: ItemProfile, schema: Schema, config: PatternConfig | None = None,
    *, rank: int = 1, rank_score: float | None = None,
) -> PairExplanation:
    """Full explanation of any two profiled items (e.g. a pair ranked by another method)."""
    config = config or PatternConfig()
    va = np.array(a.vector(schema), dtype=np.float64)
    vb = np.array(b.vector(schema), dtype=np.float64)
    e = explain_vectors(va, vb, schema, config.lack_max)
    ta, tb = _tags(a), _tags(b)
    union = ta | tb
    return PairExplanation(
        a=a.item_id, b=b.item_id, rank=rank,
        rank_score=float(e["correlation"]) if rank_score is None else rank_score,  # type: ignore[arg-type]
        tag_jaccard=len(ta & tb) / len(union) if union else 0.0,
        common_tags=tuple(sorted(ta & tb)),
        **e,  # type: ignore[arg-type]
    )


# --------------------------------------------------------------------------- all pairs
def compare(
    items: Sequence[Item],
    profiles: dict[str, ItemProfile],
    schema: Schema,
    config: PatternConfig | None = None,
    *,
    embedding_vectors: np.ndarray | None = None,
    block_size: int = 1024,
) -> list[PairExplanation]:
    """Rank all pairs of profiled items and explain the top ``config.top_k``.

    ``embedding_vectors`` (one row per profiled item, in item order) is needed only for
    rank_by='embeddings'; ``acompare`` computes it from an Embeddings object.
    """
    config = config or PatternConfig()
    kept, x = profile_matrix(items, profiles, schema)
    if len(kept) < 2:
        return []
    v = ranking_vectors(x, config.rank_by, embedding_vectors)
    groups = []
    if config.exclude_same_source:
        groups.append(_group_ids([it.source for it in kept]))
    if config.exclude_same_entity:
        groups.append(_group_ids([it.entity for it in kept]))
    top = top_k_pairs(v, config.top_k, exclude_groups=groups, block_size=block_size)
    return [
        explain_pair(profiles[kept[ia].id], profiles[kept[ib].id], schema, config, rank=r, rank_score=score)
        for r, (ia, ib, score) in enumerate(top, start=1)
    ]


async def acompare(
    items: Sequence[Item],
    profiles: dict[str, ItemProfile],
    schema: Schema,
    config: PatternConfig | None = None,
    *,
    embeddings: Embeddings | None = None,
    block_size: int = 1024,
) -> list[PairExplanation]:
    """Async ``compare``; with rank_by='embeddings', embeds the profiled items' texts first."""
    config = config or PatternConfig()
    vectors = None
    if config.rank_by == "embeddings":
        if embeddings is None:
            raise ValueError("rank_by='embeddings' needs embeddings=... (any LangChain Embeddings)")
        kept = [it for it in items if it.id in profiles]
        vectors = np.array(await embeddings.aembed_documents([it.text for it in kept]), dtype=np.float64)
    return compare(items, profiles, schema, config, embedding_vectors=vectors, block_size=block_size)


def explain_pairs(
    pairs: Sequence[tuple[str, str]],
    profiles: dict[str, ItemProfile],
    schema: Schema,
    config: PatternConfig | None = None,
) -> list[PairExplanation]:
    """Explain pairs you already chose (ids), in the given order."""
    return [
        explain_pair(profiles[a], profiles[b], schema, config, rank=i)
        for i, (a, b) in enumerate(pairs, start=1)
    ]