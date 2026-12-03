"""Local synthetic knowledge-base loading for the RAG foundation."""

import json
from pathlib import Path

from pydantic import BaseModel, Field


class KnowledgeItem(BaseModel):
    """One retrievable interview knowledge item."""

    topic: str
    category: str
    content: str
    keywords: list[str] = Field(default_factory=list)


def load_knowledge_base(
    path: str | Path | None = None,
) -> list[KnowledgeItem]:
    """Load the local JSON knowledge base."""
    if path is None:
        path = Path(__file__).resolve().parents[2] / "data" / "interview_knowledge.json"
    data_path = Path(path)

    with data_path.open("r", encoding="utf-8") as file:
        items = json.load(file)

    return [KnowledgeItem.model_validate(item) for item in items]
