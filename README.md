# langchain-pattern

Find which texts are alike, and explain **what they share, what they both lack, and where they differ**.

`langchain-pattern` turns unstructured documents (transcripts, interviews, reports, reviews, resumes…) into interpretable feature profiles with a few LLM calls, compares every pair deterministically, and writes a report whose every number comes from the computation.

- **Linear LLM cost:** about ⌈N/k⌉ + 2 calls for N items, instead of N(N−1)/2 for pairwise LLM judging (65 calls instead of 124,750 for 500 items).
- **Interpretable:** every item is scored 0–1 on named features, with an evidence phrase copied from the text for every score.
- **Honest explanations:** shared features are cosine shares (a feature counts only if *both* items have it); features both items lack are reported separately, never as similarity.
- **Reproducible and resumable:** comparison is plain matrix arithmetic; schema and profiles are checkpointed.
- **Works with any LangChain chat model and embeddings**, as a `Runnable` and as an agent `Tool`.

## The problem with RAG

A retrieval-augmented generation (RAG) app looks up passages before answering a question. When it ranks passages by topic or wording, it can miss a useful idea described in a different setting.

For example, you might ask how to make a campus delivery service faster. A passage about manufacturing has a useful rule: remove unnecessary steps before speeding things up. That same rule could help you simplify checkout or pickup for your delivery service.

## How PatternFinder helps

1. **Find the patterns.** A chat model reads a sample of your documents and names recurring approaches, such as *remove unnecessary steps before optimizing*.
2. **Score the passages.** The model scores each passage on those patterns and supplies short quotes as evidence.
3. **Use the scores for retrieval.** A RAG app can identify which patterns would help answer a question, then retrieve passages that score highly on those patterns. It can do this without embeddings.

PatternFinder provides the scoring and comparison. Your RAG app decides which passages to give the model when it writes an answer.

## Install

```bash
pip install langchain-pattern
pip install "langchain-pattern[openai,pdf]"     # ChatOpenAI (also OpenAI-compatible gateways) + PDF helper
```

## Quick start

```python
from langchain_openai import ChatOpenAI
from langchain_pattern import PatternFinder, PatternConfig, load_pdf

big = ChatOpenAI(model="gpt-4.1")          # schema + report (2 calls)
small = ChatOpenAI(model="gpt-4.1-mini")   # profiling (most calls)

finder = PatternFinder(big, profiler_llm=small, checkpoint_dir="runs/interviews")
result = finder.run([load_pdf("interviews.pdf")])

print(result.report)             # Markdown report
print(result.stats)              # items, pairs, batch size k, concurrency W, LLM calls, tokens
print(result.check().summary())  # faithfulness checks of the report
```

Any LangChain chat model works (`ChatAnthropic`, `ChatOllama`, …). For an OpenAI-compatible gateway:

```python
llm = ChatOpenAI(model="anthropic/claude-sonnet-5.5", base_url="https://your-gateway/v1", api_key="...")
```

If your gateway rejects structured-output modes, use the prompt-only JSON mode:
`PatternConfig(structured_modes=("json",))`.

### Inputs

`run()` / `arun()` take LangChain `Document`s (segmented into idea-level items), or ready-made items:

```python
finder.run(items=[Item(id="1", text="..."), Item(id="2", text="...")])
```

`items_from_records(json.load(open("items.json")))` loads items you segmented yourself.

### As a Runnable

```python
chain = finder.as_runnable()
result = chain.invoke(["first text", "second text", "third text"])   # each string is one item
results = chain.batch([docs_a, docs_b])
```

### As an agent tool

```python
tool = finder.as_tool()        # name: find_patterns(texts: list[str], top_k: int | None)

from langchain.agents import create_agent
agent = create_agent(big, tools=[tool])
```

### Best ranking + explanation

Ranking by an embedding model and explaining with the profiles often ranks topical matches best:

```python
from langchain_huggingface import HuggingFaceEmbeddings

finder = PatternFinder(
    big, profiler_llm=small,
    embeddings=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2"),
    config=PatternConfig(rank_by="embeddings"),
)
```

The explanation then describes where the two *profiles* overlap, not why the embedding ranked the pair high.

## How it works

| Stage | What happens | LLM |
|---|---|---|
| 1. Segment | clean text; split at headings, Q&A turns or paragraphs (or let an LLM group paragraphs); keep items between 120 and 500 words | optional |
| 2. Schema | an LLM proposes 5–8 features with anchors at 0, 0.5 and 1; the schema is frozen | 1 call |
| 3. Size | items per call `k = min(⌊(C·s − P)/t_max⌋, K_max)`, concurrency `W = min(⌈N/k⌉, W_max)` | — |
| 4. Profile | parallel calls score every item; invalid output falls back to simpler output modes; evidence not found in the item is retried | ⌈N/k⌉ calls |
| 5. Compare | rank all pairs; explain each top pair | — |
| 6. Explain | an LLM writes the report from the computed values only | 1 call |

For two profiles **a** and **b** (scores in [0, 1], `ā` = mean of a):

- **ranking** (`rank_by`): Pearson correlation `r` (default), cosine, or embedding cosine
- **cosine shares** `sᵢ = aᵢbᵢ / Σⱼ aⱼbⱼ`: what both items actually have (sums to 100%)
- **both-lack set** `L = {i : aᵢ ≤ τ, bᵢ ≤ τ, aᵢ < ā, bᵢ < b̄}` with `τ = 0.3`
- **ρ_L**: the part of `r` that comes from `L` (shared absence)
- **main difference**: the feature with the largest `|aᵢ − bᵢ|`

Why two measures: scores are non-negative, so cosine is high for any pair of items that "score something everywhere"; correlation removes each item's average and ranks patterns better, but its per-feature terms are positive when both items are *below* average, so it credits shared absence. Ranking by correlation and explaining by cosine shares avoids both problems.

## Configuration

All settings live in `PatternConfig` (immutable; pass overrides per run, e.g. `finder.run(docs, top_k=30)`):

| Setting | Default | Meaning |
|---|---|---|
| `min_item_words`, `max_item_words` | 120, 500 | item length control |
| `min_features`, `max_features` | 5, 8 | schema size |
| `context_tokens`, `safety` | 200,000, 0.5 | `C` and `s` in the sizing formula |
| `k_max`, `w_max` | 8, 5 | max items per call, max concurrent calls |
| `structured_modes` | `("json_schema", "json")` | output modes tried in order |
| `require_verbatim_evidence` | `True` | retry evidence not found in the item |
| `rank_by` | `"correlation"` | `"correlation"`, `"cosine"` or `"embeddings"` |
| `top_k` | 15 | pairs to explain |
| `lack_max` | 0.3 | `τ` of the both-lack set |
| `exclude_same_source`, `exclude_same_entity` | `False` | skip pairs from the same source / person |

## Development

```bash
pip install -e ".[dev]"
pytest
```

## Authors

- Sai Amrith Reddy
- Jai Akash
- Praneel N

## License

[MIT](LICENSE)
