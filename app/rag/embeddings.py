"""Local embedding helpers for lexical and semantic retrieval."""

import math
import re
from collections import Counter
from typing import Protocol, Sequence


WORD_PATTERN = re.compile(r"[a-z0-9]+")
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class TextEmbeddingModel(Protocol):
    """Interface implemented by local text-embedding models."""

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one dense vector for each input text."""


def tokenize(text: str) -> list[str]:
    """Convert text into normalized lowercase word tokens."""
    return WORD_PATTERN.findall(text.lower())


def build_local_vector(text: str, vocabulary: set[str]) -> dict[str, float]:
    """Build a deterministic term-frequency vector from a local vocabulary."""
    counts = Counter(token for token in tokenize(text) if token in vocabulary)
    if not counts:
        return {}
    length = math.sqrt(sum(count * count for count in counts.values()))
    return {token: count / length for token, count in counts.items()}


def cosine_similarity(left: dict[str, float], right: dict[str, float]) -> float:
    """Calculate cosine similarity for two sparse vectors."""
    if not left or not right:
        return 0.0
    smaller, larger = (
        (left, right) if len(left) <= len(right) else (right, left)
    )
    return sum(value * larger.get(token, 0.0) for token, value in smaller.items())


def dense_cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    """Calculate cosine similarity for two dense vectors."""
    if len(left) != len(right):
        raise ValueError("Embedding vectors must have matching dimensions")
    if not left:
        return 0.0

    dot_product = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    return dot_product / (left_norm * right_norm)


class SentenceTransformerEmbeddingModel:
    """Load and run a sentence-transformers model using local files only."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RuntimeError(
                "Semantic retrieval requires the sentence-transformers package"
            ) from error

        self.model = SentenceTransformer(
            model_name,
            local_files_only=True,
        )

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode texts into normalized dense vectors without network access."""
        if not texts:
            return []
        embeddings = self.model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embeddings.tolist()
