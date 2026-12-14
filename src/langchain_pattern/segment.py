"""Stage 1: turn LangChain Documents into idea-level Items, with length control.

Strategies (``strategy=``):
    "markers"    - split at headings ("Step 2", "Rule 5", "1.") and at sentences that
                   start with "The second thing is...".
    "qa"         - one item per question plus its answer (interviews, podcasts).
    "llm"        - an LLM groups numbered paragraphs; the text itself is never rewritten.
    "paragraphs" - split at blank lines; length control then merges short pieces.
    "auto"       - per document: markers, else qa, else llm (if a model is given), else paragraphs.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from langchain_pattern.config import PatternConfig
from langchain_pattern.types import Item

Strategy = Literal["auto", "markers", "qa", "llm", "paragraphs"]

# --------------------------------------------------------------------------- patterns
_ORDINAL = r"(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|next|last|final)"
_UNIT = r"(?:thing|step|point|rule|principle|lesson|idea|part)"
HEADING = re.compile(
    rf"^\s*(?:(?:step|rule|point|lesson|principle|chapter|part|section)\s+\d+\b"
    rf"|{_ORDINAL}\s+{_UNIT}\b"
    rf"|\d{{1,2}}[.)]\s+\S)",
    re.IGNORECASE,
)
PHRASE_MARKER = re.compile(rf"^(?:and\s+|so\s+|now\s+)?(?:the\s+)?{_ORDINAL}\s+{_UNIT}\b", re.IGNORECASE)
SPEAKER = re.compile(r"^\s*(?P<spk>[A-Z][\w.'\- ]{0,30}?)\s*:\s+(?P<rest>\S.*)$")
QUESTION_SPEAKERS = {"q", "question", "interviewer", "host", "moderator", "audience"}
# two fixed-width look-behinds (Python's re does not allow variable-width ones)
SENTENCE_SPLIT = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"'”)]))\s+(?=[\"'“(]?[A-Z0-9])")
TIMESTAMP = re.compile(r"[\[(]?\b\d{1,2}:\d{2}(?::\d{2})?\b[\])]?")
PAGE_LINE = re.compile(r"^\s*(?:page\s*)?\d+(?:\s*(?:of|/)\s*\d+)?\s*$", re.IGNORECASE)
FILLER = re.compile(r"\b(?:u+m+|u+h+|erm|uhm|hmm+)\b[,.]?\s*", re.IGNORECASE)
_END_PUNCT = (".", "?", "!", ":", '"', "”", ")")


# --------------------------------------------------------------------------- cleaning
def clean_text(text: str) -> str:
    """Normalise PDF/transcript text: join broken lines, drop headers, page numbers,
    timestamps and filler words. Paragraph breaks (blank lines) are kept."""
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    lines = [ln.strip() for ln in text.split("\n")]

    # short lines repeated 3+ times are page headers/footers
    counts = Counter(ln for ln in lines if 0 < len(ln) < 80)
    repeated = {ln for ln, c in counts.items() if c >= 3 and not HEADING.match(ln)}

    kept: list[str] = []
    for ln in lines:
        if ln in repeated or PAGE_LINE.match(ln):
            continue
        ln = TIMESTAMP.sub("", ln)
        ln = FILLER.sub("", ln)
        kept.append(re.sub(r"\s{2,}", " ", ln).strip())

    # join lines broken across line/page boundaries
    out: list[str] = []
    for ln in kept:
        if not ln:
            if out and out[-1] != "":
                out.append("")
            continue
        starts_block = bool(SPEAKER.match(ln) or HEADING.match(ln))
        if out and out[-1] and not starts_block:
            prev = out[-1]
            if prev.endswith("-") and ln[:1].islower():
                out[-1] = prev[:-1] + ln
                continue
            if not prev.endswith(_END_PUNCT):
                out[-1] = f"{prev} {ln}"
                continue
        out.append(ln)
    return "\n".join(out).strip()


def _paragraphs(text: str) -> list[str]:
    """Blank-line paragraphs; speaker turns and headings also start a new paragraph."""
    paras: list[str] = []
    for block in re.split(r"\n\s*\n", text):
        cur: list[str] = []
        for ln in block.split("\n"):
            if cur and (SPEAKER.match(ln) or HEADING.match(ln)):
                paras.append(" ".join(cur))
                cur = []
            cur.append(ln.strip())
        if cur:
            paras.append(" ".join(cur))
    return [p for p in paras if p.strip()]


def _words(text: str) -> int:
    return len(text.split())


def _short_title(text: str, n: int = 8) -> str:
    w = text.split()
    return " ".join(w[:n]) + ("..." if len(w) > n else "")


@dataclass
class _Seg:
    title: str
    text: str
    meta: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- strategies
def _split_markers(text: str) -> list[_Seg]:
    segs: list[_Seg] = []
    cur: list[str] = []
    title = ""

    def flush() -> None:
        nonlocal cur, title
        body = " ".join(cur).strip()
        if body:
            segs.append(_Seg(title or _short_title(body), body))
        cur, title = [], ""

    for para in _paragraphs(text):
        if HEADING.match(para):
            flush()
            title = _short_title(para, 10)
            cur.append(para)
            continue
        sentences = SENTENCE_SPLIT.split(para)
        for i, s in enumerate(sentences):
            if i > 0 and PHRASE_MARKER.match(s):
                flush()
                title = _short_title(s, 10)
            cur.append(s)
    flush()
    return segs


def _count_markers(text: str) -> int:
    n = 0
    for para in _paragraphs(text):
        if HEADING.match(para):
            n += 1
        n += sum(1 for i, s in enumerate(SENTENCE_SPLIT.split(para)) if i > 0 and PHRASE_MARKER.match(s))
    return n


def _turns(text: str) -> list[tuple[str, str]]:
    turns: list[tuple[str, str]] = []
    for para in _paragraphs(text):
        m = SPEAKER.match(para)
        if m:
            turns.append((m.group("spk").strip(), m.group("rest").strip()))
        elif turns:
            spk, said = turns[-1]
            turns[-1] = (spk, f"{said} {para}")
    return turns


def _question_speaker(turns: list[tuple[str, str]]) -> str | None:
    if not turns:
        return None
    speakers = Counter(s for s, _ in turns)
    for s in speakers:
        if s.lower() in QUESTION_SPEAKERS:
            return s
    # otherwise: the speaker whose turns most often end with a question mark
    ratio = {s: sum(t.rstrip().endswith("?") for sp, t in turns if sp == s) / c for s, c in speakers.items()}
    best = max(ratio, key=lambda s: ratio[s])
    return best if ratio[best] >= 0.5 else None


def _split_qa(text: str) -> list[_Seg]:
    turns = _turns(text)
    asker = _question_speaker(turns)
    segs: list[_Seg] = []
    question: str | None = None
    answer: list[str] = []

    def flush() -> None:
        nonlocal question, answer
        body = " ".join(answer).strip()
        if body:
            full = f"Question: {question}\n\nAnswer: {body}" if question else body
            title = _short_title(question, 10) if question else _short_title(body)
            meta = {"question": question} if question else {}
            segs.append(_Seg(title, full, meta))
        question, answer = None, []

    for spk, said in turns:
        if asker is not None and spk == asker:
            flush()
            question = said
        else:
            answer.append(said if asker is not None else f"{spk}: {said}")
    flush()
    return segs


def _is_qa(text: str) -> bool:
    turns = _turns(text)
    return len(turns) >= 4 and len({s for s, _ in turns}) >= 2 and _question_speaker(turns) is not None


def _split_paragraphs(text: str) -> list[_Seg]:
    return [_Seg(_short_title(p), p) for p in _paragraphs(text)]


class _Group(BaseModel):
    title: str = Field(description="Short title of the idea (max 10 words).")
    start: int = Field(ge=0, description="Index of the first paragraph of this item.")
    end: int = Field(ge=0, description="Index of the last paragraph of this item (inclusive).")


class _Grouping(BaseModel):
    items: list[_Group]


_LLM_SEGMENT_PROMPT = (
    "Below are numbered paragraphs from one document. Group CONSECUTIVE paragraphs into items so "
    "that each item expresses ONE idea, step, decision or answer. Every paragraph must belong to "
    "exactly one item. Return each item as its title and the indices of its first and last "
    "paragraph. Do not rewrite any text.\n\n"
)


def _repair_groups(groups: list[_Group], n_paras: int) -> list[tuple[str, int, int]]:
    """Sort, clamp and close gaps so the groups tile [0, n_paras)."""
    spans = sorted(
        ((g.title, max(0, min(g.start, n_paras - 1)), max(0, min(g.end, n_paras - 1))) for g in groups),
        key=lambda t: t[1],
    )
    out: list[tuple[str, int, int]] = []
    nxt = 0
    for title, s, e in spans:
        if e < s:
            s, e = e, s
        s = max(s, nxt)
        if e < s:
            continue  # fully overlapped by the previous group
        if out and s > nxt:  # gap: attach uncovered paragraphs to the previous item
            t0, s0, _ = out[-1]
            out[-1] = (t0, s0, s - 1)
        elif not out and s > 0:
            s = 0
        out.append((title, s, e))
        nxt = e + 1
    if not out:
        return [("", 0, n_paras - 1)]
    if nxt < n_paras:
        t0, s0, _ = out[-1]
        out[-1] = (t0, s0, n_paras - 1)
    return out


async def _split_llm(text: str, llm: BaseChatModel, window: int = 60) -> list[_Seg]:
    paras = _paragraphs(text)
    structured = llm.with_structured_output(_Grouping)
    segs: list[_Seg] = []
    for w0 in range(0, len(paras), window):
        chunk = paras[w0 : w0 + window]
        numbered = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(chunk))
        try:
            result = await structured.ainvoke(_LLM_SEGMENT_PROMPT + numbered)
            groups = result.items if isinstance(result, _Grouping) else _Grouping.model_validate(result).items
            spans = _repair_groups(groups, len(chunk))
        except Exception:  # model or parsing failure: fall back to paragraphs for this window
            spans = [("", i, i) for i in range(len(chunk))]
        for title, s, e in spans:
            body = " ".join(chunk[s : e + 1])
            segs.append(_Seg(title.strip() or _short_title(body), body))
    return segs


# --------------------------------------------------------------------------- length control
def _split_long(seg: _Seg, max_words: int) -> list[_Seg]:
    if _words(seg.text) <= max_words:
        return [seg]
    pieces: list[str] = []
    for para in seg.text.split("\n\n"):
        if _words(para) <= max_words:
            pieces.append(para)
            continue
        for sent in SENTENCE_SPLIT.split(para):
            if _words(sent) <= max_words:
                pieces.append(sent)
            else:
                w = sent.split()
                pieces += [" ".join(w[i : i + max_words]) for i in range(0, len(w), max_words)]

    chunks: list[str] = []
    cur: list[str] = []
    for p in pieces:
        if cur and _words(" ".join(cur)) + _words(p) > max_words:
            chunks.append(" ".join(cur))
            cur = []
        cur.append(p)
    if cur:
        chunks.append(" ".join(cur))
    return [_Seg(f"{seg.title} (part {i + 1})", c, dict(seg.meta)) for i, c in enumerate(chunks)]


def _merge_short(segs: list[_Seg], min_words: int) -> list[_Seg]:
    out: list[_Seg] = []
    carry: _Seg | None = None  # short item with no predecessor: merge into the next one
    for seg in segs:
        if carry is not None:
            seg = _Seg(carry.title, f"{carry.text}\n\n{seg.text}", {**seg.meta, **carry.meta})
            carry = None
        if _words(seg.text) < min_words:
            if out:
                prev = out[-1]
                out[-1] = _Seg(prev.title, f"{prev.text}\n\n{seg.text}", prev.meta)
            else:
                carry = seg
            continue
        out.append(seg)
    if carry is not None:  # the whole document is shorter than min_words
        out.append(carry)
    return out


def apply_length_control(segs: list[_Seg], config: PatternConfig) -> list[_Seg]:
    split = [p for s in segs for p in _split_long(s, config.max_item_words)]
    return _merge_short(split, config.min_item_words)


# --------------------------------------------------------------------------- public API
def _choose(text: str, strategy: Strategy, has_llm: bool) -> Strategy:
    if strategy != "auto":
        return strategy
    if _count_markers(text) >= 2:
        return "markers"
    if _is_qa(text):
        return "qa"
    return "llm" if has_llm else "paragraphs"


def _to_items(per_doc: list[tuple[Document, list[_Seg]]], start_id: int) -> list[Item]:
    items: list[Item] = []
    n = start_id
    for doc, segs in per_doc:
        meta = doc.metadata or {}
        for seg in segs:
            items.append(
                Item(
                    id=str(n),
                    text=seg.text,
                    title=seg.title,
                    source=meta.get("source"),
                    entity=meta.get("entity"),
                    metadata={**{k: v for k, v in meta.items() if k not in ("source", "entity")}, **seg.meta},
                )
            )
            n += 1
    return items


def segment_documents(
    documents: Sequence[Document],
    config: PatternConfig | None = None,
    strategy: Strategy = "auto",
    start_id: int = 1,
) -> list[Item]:
    """Segment documents without an LLM (strategies markers, qa, paragraphs, or auto)."""
    if strategy == "llm":
        raise ValueError("strategy='llm' needs a model: use asegment_documents(..., llm=...)")
    config = config or PatternConfig()
    per_doc: list[tuple[Document, list[_Seg]]] = []
    for doc in documents:
        text = clean_text(doc.page_content)
        chosen = _choose(text, strategy, has_llm=False)
        segs = {"markers": _split_markers, "qa": _split_qa, "paragraphs": _split_paragraphs}[chosen](text)
        per_doc.append((doc, apply_length_control(segs, config)))
    return _to_items(per_doc, start_id)


async def asegment_documents(
    documents: Sequence[Document],
    config: PatternConfig | None = None,
    strategy: Strategy = "auto",
    llm: BaseChatModel | None = None,
    start_id: int = 1,
) -> list[Item]:
    """Like ``segment_documents``, and can use an LLM to group paragraphs (strategy 'llm' or 'auto')."""
    if strategy == "llm" and llm is None:
        raise ValueError("strategy='llm' needs llm=...")
    config = config or PatternConfig()
    per_doc: list[tuple[Document, list[_Seg]]] = []
    for doc in documents:
        text = clean_text(doc.page_content)
        chosen = _choose(text, strategy, has_llm=llm is not None)
        if chosen == "llm":
            assert llm is not None
            segs = await _split_llm(text, llm)
        else:
            segs = {"markers": _split_markers, "qa": _split_qa, "paragraphs": _split_paragraphs}[chosen](text)
        per_doc.append((doc, apply_length_control(segs, config)))
    return _to_items(per_doc, start_id)


def items_from_records(records: Sequence[dict[str, Any]]) -> list[Item]:
    """Use items you already segmented, e.g. an items.json with {id, title, text, source}."""
    return [
        Item(
            id=str(r["id"]),
            text=r["text"],
            title=r.get("title"),
            source=r.get("source"),
            entity=r.get("entity"),
            metadata={k: v for k, v in r.items() if k not in ("id", "text", "title", "source", "entity")},
        )
        for r in records
    ]
