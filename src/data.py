"""Load arXiv abstracts from a local JSONL file."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Doc:
    id: str
    title: str
    abstract: str
    categories: str = ""

    @property
    def text(self) -> str:
        return f"{self.title}\n{self.abstract}"


def load_jsonl(path: Path, limit: int | None = None) -> list[Doc]:
    docs: list[Doc] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            docs.append(Doc(
                id=obj.get("id", ""),
                title=obj.get("title", "").strip().replace("\n", " "),
                abstract=obj.get("abstract", "").strip().replace("\n", " "),
                categories=obj.get("categories", ""),
            ))
            if limit is not None and len(docs) >= limit:
                break
    return docs
