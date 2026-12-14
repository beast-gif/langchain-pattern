"""PatternFinder: the full pipeline in one call, plus LangChain Runnable and Tool wrappers."""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import os
from collections.abc import Callable, Coroutine, Sequence
from typing import Any, TypeVar

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from langchain_pattern.checkpoint import CheckpointStore
from langchain_pattern.compare import acompare
from langchain_pattern.config import PatternConfig
from langchain_pattern.explain import aexplain
from langchain_pattern.llm import CallCounter
from langchain_pattern.profiling import aprofile_items
from langchain_pattern.schema_gen import agenerate_schema
from langchain_pattern.segment import Strategy, asegment_documents, items_from_records
from langchain_pattern.types import Item, PatternResult, RunStats, Schema

logger = logging.getLogger("langchain_pattern")
T = TypeVar("T")
PatternInput = Any  # list[Document] | list[Item] | list[str] | list[dict] | str | dict


def _run_sync(coro: Coroutine[Any, Any, T]) -> T:
    """Run a coroutine from sync code, also inside Jupyter/Colab where a loop is already running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
        return ex.submit(asyncio.run, coro).result()


def _items_from_texts(texts: Sequence[str]) -> list[Item]:
    return [Item(id=str(i), text=t) for i, t in enumerate(texts, start=1) if t.strip()]


def _coerce_input(inp: PatternInput) -> tuple[list[Document] | None, list[Item] | None]:
    """Accept documents, items, records, plain strings, or a dict with one of those keys."""
    if isinstance(inp, dict):
        if inp.get("items") is not None:
            return _coerce_input(list(inp["items"]))
        if inp.get("texts") is not None:
            return None, _items_from_texts(inp["texts"])
        if inp.get("documents") is not None:
            return _coerce_input(list(inp["documents"]))
        raise ValueError("input dict needs one of the keys: documents, items, texts")
    if isinstance(inp, str):
        return [Document(page_content=inp)], None
    seq = list(inp)
    if not seq:
        raise ValueError("empty input")
    if all(isinstance(x, Document) for x in seq):
        return seq, None
    if all(isinstance(x, Item) for x in seq):
        return None, seq
    if all(isinstance(x, str) for x in seq):
        return None, _items_from_texts(seq)
    if all(isinstance(x, dict) for x in seq):
        return None, items_from_records(seq)
    raise TypeError("input must be Documents, Items, strings or item dicts (not a mix)")


class PatternFinder:
    """Find which texts are alike and explain what they share, what they both lack and how they differ.

    Args:
        llm: chat model for the schema (Stage 2), LLM segmentation and the report (Stage 6).
        profiler_llm: cheaper chat model for profiling (Stage 4); defaults to ``llm``.
        embeddings: any LangChain Embeddings, used when ``config.rank_by == "embeddings"``.
        config: all settings (``PatternConfig``).
        checkpoint_dir: folder for items.json, schema.json and profiles.jsonl; a re-run resumes from it.
        segment_strategy: Stage-1 strategy for Documents ("auto", "markers", "qa", "llm", "paragraphs").
        schema: a frozen schema to reuse (skips Stage 2).
        schema_guidance: extra instruction for the schema model.
        on_progress: callback(stage, message) for progress updates.
    """

    def __init__(
        self,
        llm: BaseChatModel,
        *,
        profiler_llm: BaseChatModel | None = None,
        embeddings: Embeddings | None = None,
        config: PatternConfig | None = None,
        checkpoint_dir: str | os.PathLike[str] | None = None,
        segment_strategy: Strategy = "auto",
        schema: Schema | None = None,
        schema_guidance: str | None = None,
        on_progress: Callable[[str, str], None] | None = None,
    ) -> None:
        self.llm = llm
        self.profiler_llm = profiler_llm or llm
        self.embeddings = embeddings
        self.config = config or PatternConfig()
        self.store = CheckpointStore(checkpoint_dir) if checkpoint_dir is not None else None
        self.segment_strategy = segment_strategy
        self.schema = schema
        self.schema_guidance = schema_guidance
        self.on_progress = on_progress

    # ------------------------------------------------------------------ helpers
    def _progress(self, stage: str, message: str) -> None:
        logger.info("[%s] %s", stage, message)
        if self.on_progress:
            self.on_progress(stage, message)

    async def _items(
        self, documents: Sequence[Document] | None, items: Sequence[Item] | None, config: PatternConfig
    ) -> list[Item]:
        if items is not None:
            out = list(items)
        elif documents is not None:
            self._progress("segment", f"segmenting {len(documents)} document(s)")
            out = await asegment_documents(
                documents, config, strategy=self.segment_strategy,
                llm=self.llm if self.segment_strategy in ("auto", "llm") else None,
            )
        elif self.store and (saved := self.store.load_items()) is not None:
            out = saved
        else:
            raise ValueError("give documents=..., items=..., or a checkpoint_dir that already has items")
        if len({it.id for it in out}) != len(out):
            raise ValueError("item ids must be unique")
        if self.store:
            self.store.save_items(out)
        self._progress("segment", f"{len(out)} items")
        return out

    async def _schema(self, items: Sequence[Item], config: PatternConfig, counter: CallCounter) -> Schema:
        schema = self.schema or (self.store.load_schema() if self.store else None)
        if schema is None:
            self._progress("schema", "generating feature schema")
            schema = await agenerate_schema(items, self.llm, config, guidance=self.schema_guidance, counter=counter)
        if self.store:
            self.store.save_schema(schema)
        self._progress("schema", f"{schema.d} features: {', '.join(schema.names)}")
        return schema

    # ------------------------------------------------------------------ run
    async def arun(
        self,
        documents: Sequence[Document] | None = None,
        *,
        items: Sequence[Item] | None = None,
        **overrides: Any,
    ) -> PatternResult:
        """Run all stages. Keyword ``overrides`` change config fields for this run (e.g. top_k=30)."""
        config = self.config.model_copy(update=overrides) if overrides else self.config
        counter = CallCounter()

        its = await self._items(documents, items, config)
        if len(its) < 2:
            raise ValueError("need at least 2 items to compare")
        schema = await self._schema(its, config, counter)

        def batch_progress(done: int, total: int) -> None:
            self._progress("profile", f"batch {done}/{total}")

        prof = await aprofile_items(
            its, schema, self.profiler_llm, config,
            checkpoint=self.store, counter=counter, on_batch=batch_progress,
        )
        alloc = prof.allocation
        self._progress(
            "profile",
            f"{len(prof.profiles)}/{len(its)} profiled (k={alloc.k}, W={alloc.w}); "
            f"{prof.n_unverified} unverified; missing: {prof.missing or 'none'}",
        )

        pairs = await acompare(its, prof.profiles, schema, config, embeddings=self.embeddings)
        self._progress("compare", f"top {len(pairs)} pairs ranked by {config.rank_by}")

        report = None
        if config.write_report and pairs:
            self._progress("explain", "writing report")
            report = await aexplain(pairs, prof.profiles, its, schema, self.llm, config, counter=counter)

        n = len(prof.profiles)
        stats = RunStats(
            n_items=len(its), n_pairs=n * (n - 1) // 2,
            batch_size_k=alloc.k, concurrency_w=alloc.w, n_batches=alloc.n_batches,
            llm_calls=counter.calls, est_profile_tokens=alloc.est_tokens,
            n_unverified_profiles=prof.n_unverified,
        )
        return PatternResult(
            schema=schema, items=tuple(its), profiles=prof.profiles,
            pairs=tuple(pairs), report=report, stats=stats,
        )

    def run(
        self,
        documents: Sequence[Document] | None = None,
        *,
        items: Sequence[Item] | None = None,
        **overrides: Any,
    ) -> PatternResult:
        """Synchronous ``arun`` (also works in Jupyter/Colab)."""
        return _run_sync(self.arun(documents, items=items, **overrides))

    # ------------------------------------------------------------------ LangChain wrappers
    def as_runnable(self) -> Runnable[PatternInput, PatternResult]:
        """A Runnable: invoke/ainvoke/batch with Documents, Items, strings, item dicts or a dict of those."""

        async def _afunc(inp: PatternInput) -> PatternResult:
            docs, items = _coerce_input(inp)
            return await self.arun(docs, items=items)

        def _func(inp: PatternInput) -> PatternResult:
            return _run_sync(_afunc(inp))

        return RunnableLambda(_func, afunc=_afunc, name="PatternFinder")

    def as_tool(
        self,
        name: str = "find_patterns",
        description: str = (
            "Compare several texts and explain which ones are alike: what each similar pair shares, "
            "what both lack and where they differ. Input: a list of texts (each string is one item, "
            "at least 2) and optionally top_k, the number of pairs to explain. Returns a Markdown report."
        ),
    ) -> BaseTool:
        """A LangChain tool for agents. Each input string is treated as one item."""

        class _ToolInput(BaseModel):
            texts: list[str] = Field(min_length=2, description="The texts to compare; each string is one item.")
            top_k: int | None = Field(None, ge=1, description="How many of the most similar pairs to explain.")

        async def _acall(texts: list[str], top_k: int | None = None) -> str:
            overrides = {"top_k": top_k} if top_k else {}
            result = await self.arun(items=_items_from_texts(texts), **overrides)
            return _tool_output(result)

        def _call(texts: list[str], top_k: int | None = None) -> str:
            return _run_sync(_acall(texts, top_k))

        return StructuredTool.from_function(
            func=_call, coroutine=_acall, name=name, description=description, args_schema=_ToolInput,
        )


def _tool_output(result: PatternResult) -> str:
    lines = ["| rank | items | rank score | shared features | both lack |", "|---|---|---|---|---|"]
    for p in result.pairs:
        shared = ", ".join(f"{f} {s:.0%}" for f, s in list(p.shares.items())[:3] if s > 0)
        lines.append(
            f"| {p.rank} | {p.a} & {p.b} | {p.rank_score:.3f} | {shared or '-'} | {', '.join(p.both_lack) or '-'} |"
        )
    return (result.report or "") + "\n\n" + "\n".join(lines)