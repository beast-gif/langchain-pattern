"""Small loading helpers. Any LangChain document loader also works: pass its Documents in."""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document


def load_pdf(path: str | Path, entity: str | None = None) -> Document:
    """Load a whole PDF as one Document (pages joined). Needs ``pip install langchain-pattern[pdf]``.

    Scanned PDFs without a text layer need OCR first; this helper does not do OCR.
    """
    try:
        from pypdf import PdfReader
    except ImportError as e:  # pragma: no cover
        raise ImportError("load_pdf needs pypdf: pip install 'langchain-pattern[pdf]'") from e
    path = Path(path)
    reader = PdfReader(str(path))
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    if not text.strip():
        raise ValueError(f"{path.name} has no text layer; run OCR first")
    meta: dict[str, str] = {"source": path.name}
    if entity:
        meta["entity"] = entity
    return Document(page_content=text, metadata=meta)
