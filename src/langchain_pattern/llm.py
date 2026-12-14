"""Calling chat models for structured output, with a fallback chain of output modes and retries."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class StructuredOutputError(RuntimeError):
    """Raised when no output mode produced a valid object after all retries."""


@dataclass
class CallCounter:
    """Counts LLM calls per stage (for run statistics)."""

    calls: int = 0
    failed: int = 0
    by_stage: dict[str, int] = field(default_factory=dict)

    def record(self, stage: str, ok: bool) -> None:
        self.calls += 1
        self.by_stage[stage] = self.by_stage.get(stage, 0) + 1
        if not ok:
            self.failed += 1


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_json(text: str) -> Any:
    """Parse the first JSON object/array in a model reply (tolerates ``` fences and chatter)."""
    m = _FENCE.search(text)
    cand = m.group(1) if m else text
    starts = [i for i in (cand.find("{"), cand.find("[")) if i >= 0]
    if not starts:
        raise ValueError("no JSON object found in model output")
    start = min(starts)
    end = max(cand.rfind("}"), cand.rfind("]"))
    if end <= start:
        raise ValueError("unterminated JSON in model output")
    return json.loads(cand[start : end + 1])


def message_text(msg: BaseMessage) -> str:
    """Text content of a message, whether content is a string or a list of blocks."""
    content = msg.content
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "".join(parts)


async def ainvoke_structured(
    llm: BaseChatModel,
    schema_cls: type[T],
    system: str,
    user: str,
    *,
    modes: Sequence[str] = ("json_schema", "json"),
    retries: int = 2,
    counter: CallCounter | None = None,
    stage: str = "llm",
) -> T:
    """Return a validated ``schema_cls`` instance, trying each output mode in turn.

    Modes: 'json_schema' / 'function_calling' use ``llm.with_structured_output(method=...)``;
    'json' puts the JSON schema in the prompt and parses the reply locally.
    """
    counter = counter or CallCounter()
    errors: list[str] = []
    for mode in modes:
        runnable: Any = None
        if mode != "json":
            try:  # building the runnable fails fast if this model class does not support the mode
                runnable = llm.with_structured_output(schema_cls, method=mode)  # type: ignore[arg-type]
            except (NotImplementedError, TypeError, ValueError) as e:
                errors.append(f"{mode}: not supported ({e})")
                continue
        for attempt in range(retries + 1):
            try:
                if mode == "json":
                    instr = (
                        "\n\nReturn ONLY one JSON object that matches this JSON schema, with no other text:\n"
                        + json.dumps(schema_cls.model_json_schema())
                    )
                    msg = await llm.ainvoke([SystemMessage(system + instr), HumanMessage(user)])
                    result = schema_cls.model_validate(extract_json(message_text(msg)))
                else:
                    out = await runnable.ainvoke([SystemMessage(system), HumanMessage(user)])
                    result = out if isinstance(out, schema_cls) else schema_cls.model_validate(out)
                counter.record(stage, ok=True)
                return result
            except NotImplementedError as e:  # mode not supported by this model class
                errors.append(f"{mode}: not supported ({e})")
                break
            except Exception as e:  # noqa: BLE001 - any provider/parse error triggers retry/fallback
                counter.record(stage, ok=False)
                errors.append(f"{mode}#{attempt + 1}: {type(e).__name__}: {str(e)[:200]}")
                if attempt < retries:
                    await asyncio.sleep(min(2**attempt, 8))
    raise StructuredOutputError("all output modes failed: " + " | ".join(errors[-6:]))


async def ainvoke_text(
    llm: BaseChatModel,
    system: str,
    user: str,
    *,
    retries: int = 2,
    counter: CallCounter | None = None,
    stage: str = "llm",
) -> str:
    """Plain-text call with retries (used by the explanation stage)."""
    counter = counter or CallCounter()
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            msg = await llm.ainvoke([SystemMessage(system), HumanMessage(user)])
            counter.record(stage, ok=True)
            return message_text(msg)
        except Exception as e:  # noqa: BLE001
            counter.record(stage, ok=False)
            last = e
            if attempt < retries:
                await asyncio.sleep(min(2**attempt, 8))
    raise StructuredOutputError(f"text call failed: {last}")
