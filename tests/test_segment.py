from langchain_core.documents import Document

from langchain_pattern import PatternConfig
from langchain_pattern.segment import (
    _Group,
    _repair_groups,
    _Seg,
    apply_length_control,
    clean_text,
    items_from_records,
    segment_documents,
)


def words(n: int, w: str = "word") -> str:
    return " ".join([w] * n)


# ---------------------------------------------------------------- cleaning
def test_clean_joins_broken_lines_and_hyphens() -> None:
    raw = "The first principle is to ques-\ntion everything\nand then delete."
    assert clean_text(raw) == "The first principle is to question everything and then delete."


def test_clean_drops_page_numbers_timestamps_fillers_and_headers() -> None:
    raw = "\n".join(
        ["HEADER", "Page 1", "[00:12] So um we start here.", "HEADER", "2 of 3", "Uh, then this.", "HEADER"]
    )
    out = clean_text(raw)
    assert "HEADER" not in out and "Page" not in out and "00:12" not in out
    assert "um" not in out.split() and "Uh" not in out
    assert "we start here." in out and "then this." in out


# ---------------------------------------------------------------- length control (example from the docs)
def test_length_control_example_80_700_300() -> None:
    cfg = PatternConfig()  # min 120, max 500
    long_text = "\n\n".join([words(300, "a"), words(250, "b"), words(150, "c")])
    segs = [_Seg("intro", words(80, "i")), _Seg("long", long_text), _Seg("last", words(300, "z"))]
    out = apply_length_control(segs, cfg)
    assert [len(s.text.split()) for s in out] == [380, 400, 300]
    assert out[0].title == "intro"
    assert out[1].title == "long (part 2)"


def test_whole_short_document_is_kept() -> None:
    out = apply_length_control([_Seg("t", words(50))], PatternConfig())
    assert len(out) == 1


# ---------------------------------------------------------------- strategies
def test_markers_strategy() -> None:
    body = words(150, "x")
    text = f"Step 1: question the requirements. {body}\n\nStep 2: delete the part. {body}\n\nStep 3: simplify. {body}"
    items = segment_documents([Document(page_content=text, metadata={"source": "talk.pdf"})])
    assert len(items) == 3
    assert items[1].title.startswith("Step 2")
    assert all(it.source == "talk.pdf" for it in items)


def test_qa_strategy() -> None:
    ans = words(150, "y")
    text = "\n".join(
        ["Interviewer: What is your first rule?", f"Elon: {ans}", "Interviewer: And the second?", f"Elon: {ans}"]
    )
    items = segment_documents([Document(page_content=text)], strategy="qa")
    assert len(items) == 2
    assert items[0].metadata["question"] == "What is your first rule?"
    assert items[0].text.startswith("Question: What is your first rule?")


def test_items_never_merge_across_documents() -> None:
    docs = [Document(page_content=words(60, "a")), Document(page_content=words(60, "b"))]
    items = segment_documents(docs, strategy="paragraphs")
    assert len(items) == 2 and items[0].id == "1" and items[1].id == "2"


def test_repair_groups_fills_gaps_and_overlaps() -> None:
    groups = [_Group(title="b", start=3, end=5), _Group(title="a", start=0, end=1), _Group(title="c", start=4, end=7)]
    assert _repair_groups(groups, 8) == [("a", 0, 2), ("b", 3, 5), ("c", 6, 7)]


def test_items_from_records() -> None:
    items = items_from_records([{"id": 7, "title": "t", "text": "hello", "source": "s", "speaker": "x"}])
    assert items[0].id == "7" and items[0].metadata == {"speaker": "x"}
