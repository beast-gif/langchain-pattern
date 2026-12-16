# Reasoning-aware PDF retrieval with LangGraph

A passage about manufacturing may help answer a question about campus delivery. The passage might recommend removing unnecessary steps before optimizing a process, a rule that also applies to ordering and pickup.

PatternFinder builds a rubric of reasoning patterns from your PDF and scores the passages against it. LangGraph uses that rubric to select relevant patterns, retrieve passages, and check whether the evidence supports an answer. If evidence is weak, it revises the selected patterns and tries once more. Answers cite PDF pages. Retrieval uses the pattern scores without embeddings or a vector database.

## Run

From this example directory, using a Python 3.10+ environment:

```bash
python -m pip install -r requirements.txt
python ask_pdf.py "path/to/document.pdf"
```

Set `GEMINI_API_KEY` or enter it at the hidden prompt. Use a PDF with extractable text and at least two passages. Type `exit` to quit the question loop, or pass `--question "How can I reduce prototype costs?"` for a single answer. The first run builds a local index in `runs/`. Subsequent runs reuse it for the same PDF and model.

## Graph

```text
select_patterns → retrieve → grade_evidence
      ↑                         │       │
      └── weak, first attempt ──┘       └── enough evidence or retry used → write_answer
```

The graph state carries the question, selected patterns, retrieved passages, retrieval attempts, evidence feedback, and answer. On retry, retrieval looks for new passages and keeps the earlier evidence available. After two weak attempts, the app reports that it lacks enough evidence to answer.
