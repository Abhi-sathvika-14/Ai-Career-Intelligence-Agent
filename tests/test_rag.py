"""Offline tests for the deterministic RAG knowledge retrieval foundation."""

import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.rag.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    SentenceTransformerEmbeddingModel,
)
from app.rag.knowledge_base import KnowledgeItem
from app.rag.retriever import (
    KeywordRetriever,
    LocalRetriever,
    SemanticRetriever,
    create_retriever,
)
from app.rag.vector_store import InMemoryVectorStore


class FixtureEmbeddingModel:
    """Fixed-vector test double for retrieval plumbing, not a real embedder."""

    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            normalized = text.casefold()
            if "python web framework" in normalized:
                vector = [1.0, 0.0, 0.0]
            elif "relational database joins" in normalized:
                vector = [0.0, 1.0, 0.0]
            elif "building http services" in normalized:
                vector = [0.0, 0.0, 1.0]
            elif "unknown semantic query" in normalized:
                vector = [0.0, 0.0, 0.0]
            elif normalized.startswith("python "):
                vector = [1.0, 0.0, 0.0]
            elif normalized.startswith("django "):
                vector = [0.95, 0.05, 0.0]
            elif normalized.startswith("fastapi "):
                vector = [0.75, 0.0, 0.7]
            elif normalized.startswith("sql "):
                vector = [0.0, 1.0, 0.0]
            elif normalized.startswith("rest apis "):
                vector = [0.0, 0.0, 1.0]
            else:
                vector = [0.0, 0.0, 0.0]
            vectors.append(vector)
        return vectors


def _local_embedding_model_is_cached() -> bool:
    if importlib.util.find_spec("sentence_transformers") is None:
        return False

    model_name = os.environ.get(
        "RAG_EMBEDDING_MODEL",
        DEFAULT_EMBEDDING_MODEL,
    )
    model_path = Path(model_name)
    if model_path.is_dir():
        return (model_path / "modules.json").is_file()

    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    cached_path = try_to_load_from_cache(model_name, "modules.json")
    return isinstance(cached_path, str)


class RAGRetrieverTest(unittest.TestCase):
    def setUp(self) -> None:
        self.retriever = LocalRetriever()

    def test_python_query_retrieves_python(self) -> None:
        results = self.retriever.retrieve("Python generators decorators")
        topics = [result.item.topic for result in results]
        self.assertIn("Python", topics)

    def test_django_query_retrieves_django(self) -> None:
        results = self.retriever.retrieve("Django ORM migrations")
        topics = [result.item.topic for result in results]
        self.assertIn("Django", topics)

    def test_sql_query_retrieves_sql(self) -> None:
        results = self.retriever.retrieve("SQL joins indexes transactions")
        topics = [result.item.topic for result in results]
        self.assertIn("SQL", topics)

    def test_rest_api_query_retrieves_rest_apis(self) -> None:
        results = self.retriever.retrieve("REST API HTTP status codes")
        topics = [result.item.topic for result in results]
        self.assertIn("REST APIs", topics)

    def test_mixed_query_retrieves_multiple_topics(self) -> None:
        results = self.retriever.retrieve(
            "Python Django REST API SQL PostgreSQL",
            top_k=5,
        )
        topics = {result.item.topic for result in results}
        self.assertGreaterEqual(len(topics), 2)
        self.assertTrue(
            topics.intersection({"Python", "Django", "REST APIs", "SQL"})
        )

    def test_unknown_query_is_handled_safely(self) -> None:
        results = self.retriever.retrieve(
            "quantum blockchain pottery gardening",
            top_k=3,
        )
        self.assertEqual(results, [])

    def test_empty_query_returns_no_results(self) -> None:
        self.assertEqual(self.retriever.retrieve(""), [])
        self.assertEqual(self.retriever.retrieve("   "), [])

    def test_retrieval_is_deterministic(self) -> None:
        first = self.retriever.retrieve("FastAPI Pydantic async", top_k=3)
        second = self.retriever.retrieve("FastAPI Pydantic async", top_k=3)
        self.assertEqual(
            [(result.item.topic, result.score) for result in first],
            [(result.item.topic, result.score) for result in second],
        )

    def test_keyword_retriever_exposes_document_fields(self) -> None:
        result = KeywordRetriever().retrieve("SQL joins", top_k=1)[0]

        self.assertEqual(result.topic, "SQL")
        self.assertEqual(result.category, "Databases")
        self.assertTrue(result.content)
        self.assertGreater(result.score, 0)
        self.assertEqual(result.item.topic, result.topic)

    def test_configured_semantic_mode_falls_back_when_model_is_unavailable(self) -> None:
        with patch(
            "app.rag.retriever.SemanticRetriever",
            side_effect=RuntimeError("local model not installed"),
        ):
            with self.assertLogs("app.rag.retriever", level="WARNING") as logs:
                retriever = create_retriever("semantic")

        self.assertEqual(retriever.mode, "keyword")
        self.assertIn("local model not installed", retriever.fallback_reason)
        self.assertTrue(any("falling back" in message for message in logs.output))

    def test_environment_selects_keyword_retriever_by_default(self) -> None:
        with patch.dict(os.environ, {"RAG_RETRIEVER": "keyword"}):
            retriever = create_retriever()

        self.assertIsInstance(retriever, KeywordRetriever)

    def test_unknown_retriever_mode_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            create_retriever("unsupported")


class SemanticRetrieverTest(unittest.TestCase):
    def setUp(self) -> None:
        self.retriever = SemanticRetriever(
            embedding_model=FixtureEmbeddingModel(),
        )

    def test_semantic_retriever_initializes_with_local_embedder_interface(self) -> None:
        self.assertEqual(self.retriever.mode, "semantic")
        self.assertTrue(self.retriever.retrieve("Python web framework"))

    def test_python_web_framework_query_finds_related_topics(self) -> None:
        topics = [
            result.topic
            for result in self.retriever.retrieve("Python web framework", top_k=3)
        ]

        self.assertEqual(topics, ["Python", "Django", "FastAPI"])

    def test_relational_database_query_finds_sql(self) -> None:
        results = self.retriever.retrieve("relational database joins", top_k=2)

        self.assertEqual(results[0].topic, "SQL")

    def test_http_services_query_finds_api_topics(self) -> None:
        topics = [
            result.topic
            for result in self.retriever.retrieve("building HTTP services", top_k=3)
        ]

        self.assertEqual(topics, ["REST APIs", "FastAPI"])

    def test_semantic_top_k_and_empty_or_unknown_queries(self) -> None:
        self.assertEqual(
            len(self.retriever.retrieve("Python web framework", top_k=2)),
            2,
        )
        self.assertEqual(self.retriever.retrieve("", top_k=3), [])
        self.assertEqual(
            self.retriever.retrieve("unknown semantic query", top_k=3),
            [],
        )

    def test_semantic_results_are_stable_and_structured(self) -> None:
        first = self.retriever.retrieve("building HTTP services", top_k=3)
        second = self.retriever.retrieve("building HTTP services", top_k=3)

        self.assertEqual(first, second)
        self.assertTrue(
            all(
                result.topic
                and result.category
                and result.content
                and isinstance(result.score, float)
                for result in first
            )
        )

    def test_vector_store_breaks_score_ties_by_topic(self) -> None:
        store = InMemoryVectorStore()
        documents = [
            KnowledgeItem(
                topic="SQL",
                category="Databases",
                content="SQL content",
                keywords=["joins"],
            ),
            KnowledgeItem(
                topic="Python",
                category="Programming",
                content="Python content",
                keywords=["functions"],
            ),
        ]
        store.add_documents(documents, [[1.0, 0.0], [1.0, 0.0]])

        results = store.similarity_search([1.0, 0.0], top_k=1)

        self.assertEqual(results[0][0].topic, "Python")

    def test_sentence_transformer_is_loaded_from_local_files_only(self) -> None:
        fake_module = types.ModuleType("sentence_transformers")
        fake_model = Mock()
        fake_module.SentenceTransformer = Mock(return_value=fake_model)
        with patch.dict(sys.modules, {"sentence_transformers": fake_module}):
            embedder = SentenceTransformerEmbeddingModel("local-model")

        fake_module.SentenceTransformer.assert_called_once_with(
            "local-model",
            local_files_only=True,
        )
        fake_model.encode.return_value = types.SimpleNamespace(
            tolist=lambda: [[1.0, 0.0]]
        )
        self.assertEqual(embedder.encode(["test"]), [[1.0, 0.0]])

    @unittest.skipUnless(
        _local_embedding_model_is_cached(),
        "sentence-transformers or its local model is not available",
    )
    def test_cached_sentence_transformer_model_initializes(self) -> None:
        retriever = SemanticRetriever()

        self.assertEqual(retriever.mode, "semantic")


if __name__ == "__main__":
    unittest.main()
