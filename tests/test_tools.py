"""Offline tests for the reusable local tool layer."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.runnables import RunnableLambda

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.agents.job_matching_agent import JobMatchResult
from app.agents.job_research_agent import JobResearch
from app.agents.resume_analyzer_agent import ResumeAnalysis
from app.agents.skill_gap_agent import SkillGapResult
from app.rag.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    SentenceTransformerEmbeddingModel,
)
from app.rag.retriever import (
    RetrievedKnowledge,
    SemanticRetriever,
    create_retriever,
)
from app.tools import (
    analyze_resume,
    calculate_skill_gap,
    match_job,
    retrieve_knowledge,
)


class FakeResumeModel:
    """Structured-output test model that makes no network requests."""

    def with_structured_output(self, schema):
        result = ResumeAnalysis(
            candidate_name="Casey Example",
            education=["BSc Computer Science"],
            technical_skills=["Backend development"],
            programming_languages=["Python"],
            frameworks_and_libraries=["Django"],
            databases=["PostgreSQL"],
            tools_and_technologies=["Git"],
            projects=["Inventory API"],
            certifications=[],
            experience=["Backend Developer"],
            soft_skills=["Communication"],
            missing_information=[],
            important_keywords=["Python", "Django"],
        )
        return RunnableLambda(lambda _: result)


def _job_profile() -> JobResearch:
    return JobResearch(
        company_name="Example Company",
        job_title="Python Developer",
        job_type="Full-time",
        location="Remote",
        experience_required="Not specified",
        education_requirements=[],
        required_skills=["Python", "SQL"],
        preferred_skills=["Docker"],
        responsibilities=["Build backend services"],
        technologies=["Django", "PostgreSQL"],
        important_keywords=["Python"],
        salary_information="Not specified",
        application_information="Not specified",
        missing_information=[],
    )


class LocalToolsTest(unittest.TestCase):
    def test_all_tools_import_and_return_structured_results(self) -> None:
        resume = analyze_resume(
            "Generic Python developer resume",
            model=FakeResumeModel(),
        )
        job = _job_profile()
        match = match_job(resume, job)
        skill_gap = calculate_skill_gap(
            candidate_skills=["Python", "Django"],
            job_required_skills=["Python", "SQL"],
            job_preferred_skills=["Docker"],
            job_technologies=["Django", "PostgreSQL"],
        )

        self.assertIsInstance(resume, ResumeAnalysis)
        self.assertIsInstance(match, JobMatchResult)
        self.assertIsInstance(skill_gap, SkillGapResult)
        self.assertEqual(match, match_job(resume, job))
        self.assertEqual(
            skill_gap,
            calculate_skill_gap(
                candidate_skills=["Python", "Django"],
                job_required_skills=["Python", "SQL"],
                job_preferred_skills=["Docker"],
                job_technologies=["Django", "PostgreSQL"],
            ),
        )
        self.assertEqual(skill_gap.missing_required_skills, ["SQL"])

    def test_retrieve_knowledge_uses_configured_existing_retriever(self) -> None:
        retrievers = []

        def configured_retriever():
            retriever = create_retriever()
            retrievers.append(retriever)
            return retriever

        with (
            patch.dict("os.environ", {"RAG_RETRIEVER": "keyword"}),
            patch(
                "app.tools.knowledge_tools.create_retriever",
                side_effect=configured_retriever,
            ) as factory,
        ):
            results = retrieve_knowledge("Django ORM migrations", top_k=2)

        factory.assert_called_once_with()
        self.assertEqual(retrievers[0].mode, "keyword")
        self.assertTrue(any(item.topic == "Django" for item in results))
        self.assertTrue(all(isinstance(item, RetrievedKnowledge) for item in results))
        self.assertTrue(all(isinstance(item.score, float) for item in results))

    def test_retrieve_knowledge_uses_real_local_semantic_model(self) -> None:
        retrievers = []

        def configured_retriever():
            retriever = create_retriever()
            retrievers.append(retriever)
            return retriever

        with (
            patch.dict(
                "os.environ",
                {
                    "RAG_RETRIEVER": "semantic",
                    "RAG_EMBEDDING_MODEL": DEFAULT_EMBEDDING_MODEL,
                },
            ),
            patch(
                "app.tools.knowledge_tools.create_retriever",
                side_effect=configured_retriever,
            ),
        ):
            results = retrieve_knowledge("Python web framework", top_k=3)

        self.assertEqual(len(retrievers), 1)
        retriever = retrievers[0]
        if not isinstance(retriever, SemanticRetriever):
            reason = getattr(retriever, "fallback_reason", None)
            self.skipTest(
                "Local semantic model is unavailable; "
                f"retriever fell back to keyword mode ({reason or 'no reason reported'})"
            )

        self.assertIsInstance(
            retriever.embedding_model,
            SentenceTransformerEmbeddingModel,
        )
        self.assertTrue(results)
        self.assertTrue(all(isinstance(item, RetrievedKnowledge) for item in results))
        self.assertTrue(all(isinstance(item.score, float) for item in results))
        self.assertIn("Django", [item.topic for item in results])

    def test_empty_retrieval_query_returns_no_results(self) -> None:
        self.assertEqual(retrieve_knowledge("   "), [])

    def test_invalid_retrieval_inputs_are_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "query must be a string"):
            retrieve_knowledge(None)  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "top_k must be an integer"):
            retrieve_knowledge("Python", top_k="3")  # type: ignore[arg-type]

    def test_empty_resume_is_rejected_before_agent_initialization(self) -> None:
        with self.assertRaisesRegex(ValueError, "resume_text must not be empty"):
            analyze_resume("  ")
        with self.assertRaisesRegex(TypeError, "resume_text must be a string"):
            analyze_resume(None)  # type: ignore[arg-type]

    def test_missing_or_invalid_job_match_profiles_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "profiles are required"):
            match_job(None, _job_profile())  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "candidate_profile"):
            match_job({}, _job_profile())  # type: ignore[arg-type]

    def test_empty_skill_gap_inputs_are_safe_and_invalid_items_rejected(self) -> None:
        result = calculate_skill_gap()

        self.assertIsInstance(result, SkillGapResult)
        self.assertEqual(result.overall_skill_gap_score, 0)
        self.assertEqual(result.missing_required_skills, [])
        with self.assertRaisesRegex(TypeError, "contain only strings"):
            calculate_skill_gap(candidate_skills=["Python", 1])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
