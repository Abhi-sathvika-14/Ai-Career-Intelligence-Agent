"""In-memory vector storage and cosine-similarity search."""

from collections.abc import Sequence

from app.rag.embeddings import dense_cosine_similarity
from app.rag.knowledge_base import KnowledgeItem


class InMemoryVectorStore:
    """Store knowledge items and their embeddings in process memory."""

    def __init__(self) -> None:
        self._documents: list[KnowledgeItem] = []
        self._embeddings: list[list[float]] = []

    def add_documents(
        self,
        documents: Sequence[KnowledgeItem],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        """Add documents and matching embedding vectors."""
        if len(documents) != len(embeddings):
            raise ValueError("Each document must have exactly one embedding")

        new_embeddings = [list(map(float, vector)) for vector in embeddings]
        dimensions = {len(vector) for vector in new_embeddings if vector}
        if len(dimensions) > 1:
            raise ValueError("Embedding vectors must have matching dimensions")
        if self._embeddings and new_embeddings:
            existing_dimensions = {
                len(vector) for vector in self._embeddings if vector
            }
            if dimensions and existing_dimensions != dimensions:
                raise ValueError("Embedding vectors must have matching dimensions")

        self._documents.extend(documents)
        self._embeddings.extend(new_embeddings)

    def similarity_search(
        self,
        query_embedding: Sequence[float],
        top_k: int = 3,
    ) -> list[tuple[KnowledgeItem, float]]:
        """Return the top-k documents in deterministic similarity order."""
        if top_k <= 0 or not query_embedding:
            return []

        ranked = [
            (document, dense_cosine_similarity(query_embedding, embedding))
            for document, embedding in zip(self._documents, self._embeddings)
        ]
        ranked.sort(
            key=lambda result: (
                -result[1],
                result[0].topic.casefold(),
                result[0].category.casefold(),
                result[0].content.casefold(),
            )
        )
        return ranked[:top_k]
