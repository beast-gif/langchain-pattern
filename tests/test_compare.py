import numpy as np
import pytest
from langchain_core.embeddings import Embeddings

from langchain_pattern import FeatureSpec, Item, ItemProfile, PatternConfig, Schema
from langchain_pattern.compare import (
    acompare,
    compare,
    correlation_matrix,
    cosine_matrix,
    explain_pairs,
    top_k_pairs,
)

NAMES = ["subtraction", "questioning", "speed", "first_principles", "actionable"]
SCHEMA = Schema(features=tuple(
    FeatureSpec(name=n, description="d", anchor_0="0", anchor_05="m", anchor_1="1") for n in NAMES
))
VEC = {
    "a": [1.0, 0.8, 0.0, 0.2, 1.0],   # deletion item
    "b": [1.0, 0.6, 0.0, 0.1, 0.9],   # genuine match
    "g": [0.6, 0.6, 0.7, 0.6, 0.7],   # generic item
}


def _profiles(tags: dict[str, tuple[str, ...]] | None = None) -> dict[str, ItemProfile]:
    tags = tags or {}
    return {
        k: ItemProfile(item_id=k, scores=dict(zip(NAMES, v)), evidence={}, tags=tags.get(k, ()))
        for k, v in VEC.items()
    }


ITEMS = [Item(id=k, text=f"text {k}", source=s) for k, s in [("a", "s1"), ("b", "s2"), ("g", "s1")]]


def test_matrices_match_paper_example() -> None:
    x = np.array([VEC["a"], VEC["b"], VEC["g"]])
    r, c = correlation_matrix(x), cosine_matrix(x)
    assert r[0, 1] == pytest.approx(0.984, abs=1e-3)
    assert r[0, 2] == pytest.approx(-0.195, abs=1e-3)
    assert r[1, 2] == pytest.approx(-0.140, abs=1e-3)
    assert c[0, 1] == pytest.approx(0.993, abs=1e-3)
    assert c[0, 2] == pytest.approx(0.809, abs=1e-3)
    assert c[1, 2] == pytest.approx(0.779, abs=1e-3)


def test_correlation_vs_cosine_ranking() -> None:
    cor = compare(ITEMS, _profiles(), SCHEMA, PatternConfig(top_k=3))
    cos = compare(ITEMS, _profiles(), SCHEMA, PatternConfig(top_k=3, rank_by="cosine"))
    assert [(p.a, p.b) for p in cor] == [("a", "b"), ("b", "g"), ("a", "g")]
    assert [(p.a, p.b) for p in cos] == [("a", "b"), ("a", "g"), ("b", "g")]


def test_explanation_of_top_pair() -> None:
    p = compare(ITEMS, _profiles({"a": ("delete", "rules"), "b": ("Delete",)}), SCHEMA, PatternConfig(top_k=1))[0]
    assert p.rank == 1 and p.rank_score == pytest.approx(0.984, abs=1e-3)
    assert p.shares["subtraction"] == pytest.approx(1.00 / 2.40)
    assert p.shares["actionable"] == pytest.approx(0.90 / 2.40)
    assert p.shares["speed"] == 0.0
    assert sum(p.shares.values()) == pytest.approx(1.0)
    assert list(p.shares)[:2] == ["subtraction", "actionable"]          # sorted by share
    assert p.both_lack == ("speed", "first_principles")                 # ordered by product
    assert p.rho_l == pytest.approx(0.480 / 0.840)
    assert (p.main_difference, p.difference) == ("questioning", pytest.approx(0.2))
    assert p.common_tags == ("delete",) and p.tag_jaccard == pytest.approx(1 / 2)


def test_constant_profile_has_zero_correlation_and_no_rho() -> None:
    profiles = _profiles()
    profiles["c"] = ItemProfile(item_id="c", scores=dict.fromkeys(NAMES, 0.5), evidence={})
    p = explain_pairs([("a", "c")], profiles, SCHEMA)[0]
    assert p.correlation == 0.0 and p.rho_l is None


def test_exclude_same_source() -> None:
    pairs = compare(ITEMS, _profiles(), SCHEMA, PatternConfig(top_k=3, exclude_same_source=True))
    assert ("a", "g") not in [(p.a, p.b) for p in pairs]                # both from s1
    assert len(pairs) == 2


def test_blockwise_top_k_equals_full_sort() -> None:
    rng = np.random.default_rng(0)
    v = rng.normal(size=(40, 6))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    full = v @ v.T
    iu, ju = np.triu_indices(40, 1)
    expected = sorted(zip(full[iu, ju], iu, ju), key=lambda t: (-t[0], t[1], t[2]))[:25]
    for block in (1, 7, 1024):
        got = top_k_pairs(v, 25, block_size=block)
        assert [(a, b) for a, b, _ in got] == [(int(i), int(j)) for _, i, j in expected]


class _FixedEmbeddings(Embeddings):
    """Puts 'a' and 'g' close together, 'b' far away."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        table = {"text a": [1.0, 0.0], "text g": [0.9, 0.1], "text b": [0.0, 1.0]}
        return [table[t] for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


async def test_rank_by_embeddings_explains_with_profiles() -> None:
    cfg = PatternConfig(top_k=1, rank_by="embeddings")
    p = (await acompare(ITEMS, _profiles(), SCHEMA, cfg, embeddings=_FixedEmbeddings()))[0]
    assert (p.a, p.b) == ("a", "g")                                     # chosen by the embedding
    assert p.rank_score == pytest.approx(0.9 / np.hypot(0.9, 0.1))
    assert p.correlation == pytest.approx(-0.195, abs=1e-3)             # explained by the profiles


async def test_rank_by_embeddings_requires_model() -> None:
    with pytest.raises(ValueError):
        await acompare(ITEMS, _profiles(), SCHEMA, PatternConfig(rank_by="embeddings"))