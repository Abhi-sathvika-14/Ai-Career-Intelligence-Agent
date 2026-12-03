"""Focused tests for optional Interview Agent MCP retrieval."""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.agents.interview_agent import InterviewAgent, InterviewPreparation
from app.agents.job_research_agent import JobResearch
from app.agents.resume_analyzer_agent import ResumeAnalysis
from app.agents.skill_gap_agent import SkillGapResult
from app.mcp.client import MCPClientAdapter, MCPClientError
from app.mcp.server import create_mcp_server
from app.rag.embeddings import DEFAULT_EMBEDDING_MODEL, SentenceTransformerEmbeddingModel
from app.rag.retriever import KeywordRetriever, SemanticRetriever, create_retriever


def _candidate() -> ResumeAnalysis:
    return ResumeAnalysis(
        candidate_name="Generic Candidate",
        education=["BSc Computer Science"],
        technical_skills=["Backend development", "REST APIs"],
        programming_languages=["Python", "SQL"],
        frameworks_and_libraries=["Django"],
        databases=["PostgreSQL"],
        tools_and_technologies=["Git", "Docker"],
        projects=["Inventory API"],
        certifications=[],
        experience=["Software Developer with 4 years of experience"],
        soft_skills=["Communication", "Teamwork"],
        missing_information=[],
        important_keywords=["Python", "Django", "PostgreSQL"],
    )


def _job() -> JobResearch:
    return JobResearch(
        company_name="Generic Software",
        job_title="Python Django Developer",
        job_type="Full-time",
        location="Remote",
        experience_required="3 years",
        education_requirements=["Bachelor's degree"],
        required_skills=["Python", "Django", "REST APIs"],
        preferred_skills=["Redis"],
        responsibilities=["Build Python web applications"],
        technologies=["Django", "PostgreSQL", "Redis"],
        important_keywords=["Python", "Django"],
        salary_information="Not specified",
        application_information="Submit an application",
        missing_information=[],
    )


def _query_job() -> JobResearch:
    return JobResearch(
        company_name="Example Software",
        job_title="Python web framework",
        job_type="Full-time",
        location="Remote",
        experience_required="Not specified",
        education_requirements=[],
        required_skills=[],
        preferred_skills=[],
        responsibilities=[],
        technologies=[],
        important_keywords=[],
        salary_information="Not specified",
        application_information="Not specified",
        missing_information=[],
    )


def _skill_gap() -> SkillGapResult:
    return SkillGapResult(
        overall_skill_gap_score=25,
        matched_skills=["Python", "Django"],
        missing_required_skills=["REST APIs"],
        missing_preferred_skills=["Redis"],
        missing_technologies=[],
        skill_priorities=[],
        learning_recommendations=["Practice REST APIs and Redis"],
        strengths=["Matches Python and Django"],
        summary="The candidate has a small skill gap.",
    )


class InterviewAgentMCPTest(unittest.TestCase):
    def test_direct_mode_remains_the_default_retrieval_path(self) -> None:
        with patch.dict(
            os.environ,
            {"INTERVIEW_RAG_MODE": "direct", "RAG_RETRIEVER": "keyword"},
        ):
            agent = InterviewAgent()
            results = agent.retrieve_knowledge(
                candidate=None,
                job=_job(),
                skill_gap=None,
            )

        self.assertEqual(agent.rag_mode, "direct")
        self.assertEqual(agent.retriever.mode, "keyword")
        self.assertTrue(results)

    def test_direct_mode_still_uses_real_semantic_retrieval(self) -> None:
        with patch.dict(
            os.environ,
            {
                "INTERVIEW_RAG_MODE": "direct",
                "RAG_RETRIEVER": "semantic",
                "RAG_EMBEDDING_MODEL": DEFAULT_EMBEDDING_MODEL,
            },
        ):
            agent = InterviewAgent()
            results = agent.retrieve_knowledge(
                candidate=None,
                job=_query_job(),
                skill_gap=None,
            )

        if not isinstance(agent.retriever, SemanticRetriever):
            reason = getattr(agent.retriever, "fallback_reason", None)
            self.skipTest(
                "Local semantic model unavailable for direct mode "
                f"({reason or 'retriever selected keyword mode'})"
            )

        self.assertIsInstance(
            agent.retriever.embedding_model,
            SentenceTransformerEmbeddingModel,
        )
        self.assertIn("Django", [item.topic for item in results])

    def test_mcp_mode_passes_semantic_results_into_interview_output(self) -> None:
        try:
            server = create_mcp_server()
        except RuntimeError as error:
            self.skipTest(f"MCP server runtime unavailable: {error}")

        server_retrievers = []

        def configured_server_retriever():
            retriever = create_retriever()
            server_retrievers.append(retriever)
            return retriever

        with (
            patch.dict(
                os.environ,
                {
                    "INTERVIEW_RAG_MODE": "mcp",
                    "RAG_RETRIEVER": "semantic",
                    "RAG_EMBEDDING_MODEL": DEFAULT_EMBEDDING_MODEL,
                },
            ),
            patch(
                "app.agents.interview_agent.create_retriever",
                return_value=KeywordRetriever(),
            ),
            patch(
                "app.tools.knowledge_tools.create_retriever",
                side_effect=configured_server_retriever,
            ),
        ):
            agent = InterviewAgent(
                mcp_client_factory=lambda: MCPClientAdapter(server)
            )
            with self.assertNoLogs(
                "app.agents.interview_agent",
                level="WARNING",
            ):
                result = agent.prepare(
                    candidate=_candidate(),
                    job=_job(),
                    skill_gap=_skill_gap(),
                )

        if not server_retrievers or not isinstance(
            server_retrievers[0],
            SemanticRetriever,
        ):
            reason = (
                getattr(server_retrievers[0], "fallback_reason", None)
                if server_retrievers
                else "retriever was not constructed"
            )
            self.skipTest(
                "Local semantic model unavailable for MCP mode "
                f"({reason or 'keyword retriever was selected'})"
            )

        self.assertIsInstance(
            server_retrievers[0].embedding_model,
            SentenceTransformerEmbeddingModel,
        )
        self.assertEqual(agent.rag_mode, "mcp")
        self.assertIsInstance(result, InterviewPreparation)
        self.assertIn("Django", result.retrieved_topics)
        self.assertEqual(
            set(result.model_dump()),
            {
                "role",
                "technical_questions",
                "hr_questions",
                "project_questions",
                "skill_gap_questions",
                "preparation_topics",
                "recommended_focus_areas",
                "retrieved_topics",
            },
        )

    def test_mcp_failure_is_logged_and_falls_back_to_direct_retrieval(self) -> None:
        def failed_client_factory() -> MCPClientAdapter:
            raise MCPClientError("test MCP transport failure")

        with patch.dict(
            os.environ,
            {"INTERVIEW_RAG_MODE": "mcp", "RAG_RETRIEVER": "keyword"},
        ):
            agent = InterviewAgent(mcp_client_factory=failed_client_factory)
            with self.assertLogs(
                "app.agents.interview_agent",
                level="WARNING",
            ) as logs:
                results = agent.retrieve_knowledge(
                    candidate=None,
                    job=_job(),
                    skill_gap=None,
                )

        self.assertTrue(results)
        self.assertIn("falling back to direct retrieval", logs.output[0])
        self.assertIn("test MCP transport failure", logs.output[0])
        self.assertTrue(
            all(item.topic for item in results),
        )


if __name__ == "__main__":
    unittest.main()
