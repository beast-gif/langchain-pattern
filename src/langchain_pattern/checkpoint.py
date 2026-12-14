"""Checkpoint store: the frozen schema and every validated profile, written as soon as available."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path

from langchain_pattern.types import Item, ItemProfile, Schema


class CheckpointStore:
    """Files in ``directory``: items.json, schema.json, profiles.jsonl (one profile per line)."""

    def __init__(self, directory: str | Path) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.items_path = self.dir / "items.json"
        self.schema_path = self.dir / "schema.json"
        self.profiles_path = self.dir / "profiles.jsonl"

    # items
    def save_items(self, items: Sequence[Item]) -> None:
        self.items_path.write_text(
            json.dumps([it.model_dump() for it in items], ensure_ascii=False, indent=1), encoding="utf-8"
        )

    def load_items(self) -> list[Item] | None:
        if not self.items_path.exists():
            return None
        return [Item.model_validate(r) for r in json.loads(self.items_path.read_text(encoding="utf-8"))]

    # schema
    def save_schema(self, schema: Schema) -> None:
        self.schema_path.write_text(schema.model_dump_json(indent=2), encoding="utf-8")

    def load_schema(self) -> Schema | None:
        if not self.schema_path.exists():
            return None
        return Schema.model_validate_json(self.schema_path.read_text(encoding="utf-8"))

    # profiles
    def append_profiles(self, profiles: Iterable[ItemProfile]) -> None:
        with self.profiles_path.open("a", encoding="utf-8") as f:
            for p in profiles:
                f.write(p.model_dump_json() + "\n")
            f.flush()

    def load_profiles(self, schema: Schema | None = None) -> dict[str, ItemProfile]:
        """Saved profiles (the last line wins per item). With ``schema``, drop profiles that
        do not cover every feature of that schema."""
        out: dict[str, ItemProfile] = {}
        if not self.profiles_path.exists():
            return out
        for line in self.profiles_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                p = ItemProfile.model_validate_json(line)
                out[p.item_id] = p
        if schema is not None:
            out = {k: p for k, p in out.items() if all(f in p.scores for f in schema.names)}
        return out

    def clear_profiles(self) -> None:
        self.profiles_path.unlink(missing_ok=True)
