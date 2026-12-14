"""Stage 6: an LLM writes the report from computed values only, plus automatic faithfulness checks."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from langchain_core.language_models import BaseChatModel

from langchain_pattern.config import PatternConfig
from langchain_pattern.llm import CallCounter, ainvoke_text
from langchain_pattern.profiling import evidence_found
from langchain_pattern.types import Item, ItemProfile, PairExplanation, Schema

EXPLAINER_SYSTEM = """You explain why pairs of items are similar. All numbers below were computed by code
and are correct: do NOT recompute, round differently or invent any number. For each pair:
1. Start with a heading exactly like the one given: "### [id] title vs [id] title".
2. State what the two items have in common, using ONLY the "shared features" list and the common tags.
3. State what both lack, from the "both lack" list (e.g. "neither is about speed"); skip this if the list
   is empty. NEVER describe a feature from the "both lack" list as something the items share.
4. State the main difference, from the "main difference" line.
Support every claim with the evidence phrases given. When you mention a number, copy it exactly as written.
Finish with a short "## Overview" of the patterns across all pairs. Describe only what the texts and
scores show; stay neutral and do not praise or criticise anyone. Use Markdown."""


def _f2(x: float) -> str:
    return f"{x:.2f}"


def _f3(x: float) -> str:
    return f"{x:.3f}"


def _pct(x: float) -> str:
    # round half up (37.5 -> 38); the tiny epsilon absorbs float error such as 37.49999999999999
    return f"{math.floor(100 * x + 0.5 + 1e-9)}%"


def _label(it: Item | None, iid: str) -> str:
    if it is None:
        return f"[{iid}]"
    parts = [f"[{iid}]"]
    if it.title:
        parts.append(it.title)
    if it.source:
        parts.append(f"(source {it.source})")
    return " ".join(parts)


def pair_block(
    p: PairExplanation,
    profiles: dict[str, ItemProfile],
    items_by_id: dict[str, Item],
    config: PatternConfig,
) -> str:
    """The computed values for one pair, exactly as the explainer sees them."""
    pa, pb = profiles[p.a], profiles[p.b]
    shared = [(f, s) for f, s in p.shares.items() if s >= config.min_share_to_report]
    lines = [
        f"### {_label(items_by_id.get(p.a), p.a)}  vs  {_label(items_by_id.get(p.b), p.b)}",
        f"ranked by {config.rank_by}; rank score = {_f3(p.rank_score)}; correlation = {_f3(p.correlation)}; "
        f"cosine = {_f3(p.cosine)}; tag overlap = {_f2(p.tag_jaccard)}; "
        f"common tags: {', '.join(p.common_tags) or 'none'}",
        "shared features: " + (", ".join(f"{f} {_pct(s)}" for f, s in shared) or "none"),
        "both lack: "
        + (", ".join(f"{f} (A = {_f2(pa.scores[f])}, B = {_f2(pb.scores[f])})" for f in p.both_lack) or "none")
        + (f"; share of r from both-lack = {_pct(p.rho_l)}" if p.both_lack and p.rho_l is not None else ""),
    ]
    for f, s in shared[:3]:
        if s > 0:
            lines.append(
                f'- {f}: A = {_f2(pa.scores[f])} ("{pa.evidence.get(f, "")}"), '
                f'B = {_f2(pb.scores[f])} ("{pb.evidence.get(f, "")}")'
            )
    f = p.main_difference
    lines.append(
        f'- main difference: {f}: A = {_f2(pa.scores[f])} ("{pa.evidence.get(f, "")}"), '
        f'B = {_f2(pb.scores[f])} ("{pb.evidence.get(f, "")}")'
    )
    return "\n".join(lines)


def build_explainer_input(
    pairs: Sequence[PairExplanation],
    profiles: dict[str, ItemProfile],
    items: Sequence[Item],
    schema: Schema,
    config: PatternConfig,
) -> str:
    by_id = {it.id: it for it in items}
    return (
        "Feature schema:\n" + schema.rubric()
        + "\n\nShared features are cosine shares (each counts only features both items actually have).\n\n"
        + "Top pairs:\n\n"
        + "\n\n".join(pair_block(p, profiles, by_id, config) for p in pairs)
    )


async def aexplain(
    pairs: Sequence[PairExplanation],
    profiles: dict[str, ItemProfile],
    items: Sequence[Item],
    schema: Schema,
    llm: BaseChatModel,
    config: PatternConfig | None = None,
    *,
    counter: CallCounter | None = None,
) -> str:
    """Write the Markdown report for the given pairs (one LLM call)."""
    config = config or PatternConfig()
    if not pairs:
        return "No pairs to explain."
    user = build_explainer_input(pairs, profiles, items, schema, config)
    return await ainvoke_text(
        llm, EXPLAINER_SYSTEM, user, retries=config.max_retries, counter=counter, stage="explain"
    )


# --------------------------------------------------------------------------- faithfulness checks
NEGATION = re.compile(
    r"\b(neither|nor|lack|lacks|lacking|not|no|none|absent|absence|without|missing|little|low|zero)\b",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?%?")
_HEADING = re.compile(r"^#{1,6}\s.*?\[([^\]]+)\].*?\[([^\]]+)\]", re.MULTILINE)
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass
class FaithfulnessReport:
    n_numbers: int = 0
    n_matched: int = 0
    unmatched: list[tuple[str, str]] = field(default_factory=list)          # (number, context)
    flagged_sentences: list[tuple[str, str]] = field(default_factory=list)  # (feature, sentence)
    evidence_total: int = 0
    evidence_verbatim: int = 0
    unverified_profiles: int = 0

    @property
    def number_accuracy(self) -> float:
        return self.n_matched / self.n_numbers if self.n_numbers else 1.0

    @property
    def evidence_rate(self) -> float:
        return self.evidence_verbatim / self.evidence_total if self.evidence_total else 1.0

    def summary(self) -> str:
        return (
            f"numbers matching computed values: {self.n_matched}/{self.n_numbers} ({self.number_accuracy:.1%}); "
            f"sentences that may call a lacked feature shared: {len(self.flagged_sentences)}; "
            f"evidence found in the item: {self.evidence_verbatim}/{self.evidence_total} ({self.evidence_rate:.1%}); "
            f"unverified profiles: {self.unverified_profiles}"
        )


def _allowed_values(
    pairs: Sequence[PairExplanation], profiles: dict[str, ItemProfile]
) -> tuple[list[float], list[float], set[str]]:
    decimals: list[float] = []
    percents: list[float] = []
    ids: set[str] = set()
    for p in pairs:
        ids |= {p.a, p.b}
        decimals += [p.rank_score, p.correlation, p.cosine, p.tag_jaccard, p.difference]
        percents += [100 * s for s in p.shares.values()]
        if p.rho_l is not None:
            percents.append(100 * p.rho_l)
        for pid in (p.a, p.b):
            decimals += list(profiles[pid].scores.values())
    return decimals, percents, ids


def _check_numbers(
    report: str, pairs: Sequence[PairExplanation], profiles: dict[str, ItemProfile], rep: FaithfulnessReport
) -> None:
    decimals, percents, ids = _allowed_values(pairs, profiles)
    text = report.replace("−", "-")
    for m in _NUMBER.finditer(text):
        tok = m.group(0)
        is_pct = tok.endswith("%")
        num = tok.rstrip("%")
        val = float(num)
        if not is_pct and "." not in num:
            if num.lstrip("-") in ids or 0 <= val <= max(10, len(pairs)):
                continue  # item ids, ranks and small counts are not computed values
        rep.n_numbers += 1
        if is_pct:
            ok = any(abs(val - v) <= 1.0 for v in percents) or any(abs(val - 100 * v) <= 1.0 for v in decimals)
        else:
            ok = any(abs(val - v) <= 0.005 for v in decimals)
        if ok:
            rep.n_matched += 1
        else:
            rep.unmatched.append((tok, text[max(0, m.start() - 60) : m.end() + 40].replace("\n", " ")))


def _sections(report: str, pairs: Sequence[PairExplanation]) -> list[tuple[PairExplanation, str]]:
    """Split the report into pair sections using the '### [a] ... vs [b] ...' headings."""
    by_ids = {frozenset((p.a, p.b)): p for p in pairs}
    heads = list(_HEADING.finditer(report))
    out: list[tuple[PairExplanation, str]] = []
    for i, h in enumerate(heads):
        pair = by_ids.get(frozenset((h.group(1).strip(), h.group(2).strip())))
        if pair is None:
            continue
        end = heads[i + 1].start() if i + 1 < len(heads) else len(report)
        out.append((pair, report[h.end() : end]))
    return out


def _check_lacked(report: str, pairs: Sequence[PairExplanation], rep: FaithfulnessReport) -> None:
    for pair, body in _sections(report, pairs):
        for sent in _SENTENCE.split(body):
            low = sent.lower()
            for f in pair.both_lack:
                if (f in low or f.replace("_", " ") in low) and not NEGATION.search(sent):
                    rep.flagged_sentences.append((f, sent.strip()))


def _check_evidence(
    items: Sequence[Item], profiles: dict[str, ItemProfile], schema: Schema, rep: FaithfulnessReport
) -> None:
    by_id = {it.id: it for it in items}
    for pid, prof in profiles.items():
        it = by_id.get(pid)
        if it is None:
            continue
        rep.unverified_profiles += int(not prof.evidence_verified)
        for f in schema.names:
            ev = prof.evidence.get(f, "")
            if not ev:
                continue
            rep.evidence_total += 1
            rep.evidence_verbatim += int(evidence_found(ev, it.text))


def check_report(
    report: str,
    pairs: Sequence[PairExplanation],
    profiles: dict[str, ItemProfile],
    items: Sequence[Item],
    schema: Schema,
) -> FaithfulnessReport:
    """Automatic faithfulness checks of a Stage-6 report (no LLM calls)."""
    rep = FaithfulnessReport()
    _check_numbers(report, pairs, profiles, rep)
    _check_lacked(report, pairs, rep)
    _check_evidence(items, profiles, schema, rep)
    return rep