"""Keyword and semantic retrievers with a shared result and interface."""

import logging
import os
from typing import Protocol, runtime_checkable

from pydantic import BaseModel

from app.rag.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    SentenceTransformerEmbeddingModel,
    TextEmbeddingModel,
    build_local_vector,
    cosine_similarity,
    tokenize,
)
from app.rag.knowledge_base import KnowledgeItem, load_knowledge_base
from app.rag.vector_store import InMemoryVectorStore


logger = logging.getLogger(__name__)


class RetrievedKnowledge(BaseModel):
    """Public retrieval result, independent of the retrieval implementation."""

    topic: str
    category: str
    content: str
    keywords: list[str]
    score: float

    @property
    def item(self) -> KnowledgeItem:
        """Compatibility accessor for callers of the original lexical retriever."""
        return KnowledgeItem(
            topic=self.topic,
            category=self.category,
            content=self.content,
            keywords=self.keywords,
        )


@runtime_checkable
class Retriever(Protocol):
    """Common interface consumed by the Interview Agent."""

    mode: str

    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievedKnowledge]:
        """Return the most relevant local knowledge items."""


def _document_text(item: KnowledgeItem) -> str:
    return " ".join(
        [item.topic, item.category, item.content, " ".join(item.keywords)]
    )


class KeywordRetriever:
    """Retrieve knowledge using local normalized term-frequency vectors."""

    mode = "keyword"

    def __init__(
        self,
        knowledge_items: list[KnowledgeItem] | None = None,
        fallback_reason: str | None = None,
    ) -> None:
        self.knowledge_items = (
            knowledge_items
            if knowledge_items is not None
            else load_knowledge_base()
        )
        self.fallback_reason = fallback_reason
        searchable_text = " ".join(
            _document_text(item) for item in self.knowledge_items
        )
        self.vocabulary = set(tokenize(searchable_text))
        self.item_vectors = [
            build_local_vector(_document_text(item), self.vocabulary)
            for item in self.knowledge_items
        ]

    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievedKnowledge]:
        """Return lexical matches ordered by cosine similarity and topic."""
        if not query.strip() or top_k <= 0:
            return []

        query_vector = build_local_vector(query, self.vocabulary)
        if not query_vector:
            return []

        ranked: list[tuple[KnowledgeItem, float]] = []
        for item, item_vector in zip(self.knowledge_items, self.item_vectors):
            score = cosine_similarity(query_vector, item_vector)
            if score > 0:
                ranked.append((item, score))

        ranked.sort(key=lambda result: (-result[1], result[0].topic.casefold()))
        return [
            RetrievedKnowledge(
                topic=item.topic,
                category=item.category,
                content=item.content,
                keywords=item.keywords,
                score=round(score, 6),
            )
            for item, score in ranked[:top_k]
        ]


class LocalRetriever(KeywordRetriever):
    """Backward-compatible name for the original keyword retriever."""


class SemanticRetriever:
    """Retrieve knowledge by cosine similarity between local text embeddings."""

    mode = "semantic"

    def __init__(
        self,
        knowledge_items: list[KnowledgeItem] | None = None,
        embedding_model: TextEmbeddingModel | None = None,
        vector_store: InMemoryVectorStore | None = None,
        model_name: str | None = None,
    ) -> None:
        self.knowledge_items = (
            knowledge_items
            if knowledge_items is not None
            else load_knowledge_base()
        )
        self.embedding_model = (
            embedding_model
            if embedding_model is not None
            else SentenceTransformerEmbeddingModel(
                model_name
                or os.environ.get(
                    "RAG_EMBEDDING_MODEL",
                    DEFAULT_EMBEDDING_MODEL,
                )
            )
        )
        self.vector_store = (
            vector_store if vector_store is not None else InMemoryVectorStore()
        )
        document_embeddings = self.embedding_model.encode(
            [_document_text(item) for item in self.knowledge_items]
        )
        self.vector_store.add_documents(
            self.knowledge_items,
            document_embeddings,
        )

    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievedKnowledge]:
        """Return semantically similar items using the local vector store."""
        if not query.strip() or top_k <= 0:
            return []

        query_embeddings = self.embedding_model.encode([query])
        if not query_embeddings or not query_embeddings[0]:
            return []

        matches = self.vector_store.similarity_search(
            query_embeddings[0],
            top_k=top_k,
        )
        return [
            RetrievedKnowledge(
                topic=item.topic,
                category=item.category,
                content=item.content,
                keywords=item.keywords,
                score=round(score, 6),
            )
            for item, score in matches
            if score > 0
        ]


def create_retriever(mode: str | None = None) -> Retriever:
    """Create the configured retriever, falling back safely to keyword search."""
    selected_mode = (
        mode if mode is not None else os.environ.get("RAG_RETRIEVER", "keyword")
    ).strip().casefold()

    if selected_mode == "keyword":
        logger.info("Using keyword RAG retrieval")
        return KeywordRetriever()
    if selected_mode == "semantic":
        try:
            retriever = SemanticRetriever()
        except Exception as error:
            reason = f"{type(error).__name__}: {error}"
            logger.warning(
                "Semantic RAG retrieval unavailable; falling back to keyword "
                "retrieval (%s)",
                reason,
            )
            return KeywordRetriever(fallback_reason=reason)
        logger.info("Using semantic RAG retrieval")
        return retriever

    raise ValueError(
        f"Unsupported RAG_RETRIEVER mode {selected_mode!r}; "
        "choose 'keyword' or 'semantic'"
    )
