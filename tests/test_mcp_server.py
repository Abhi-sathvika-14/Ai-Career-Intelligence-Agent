"""Tests for the MCP adapter and its existing-tool delegation."""

import inspect
import os
import sys
import unittest
from pathlib import Path
from typing import get_type_hints
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.agents.job_matching_agent import JobMatchResult
from app.agents.job_research_agent import JobResearch
from app.agents.resume_analyzer_agent import ResumeAnalysis
from app.agents.skill_gap_agent import SkillGapResult
from app.mcp.server import (
    MCP_TOOL_HANDLERS,
    MCP_TOOL_NAMES,
    analyze_resume_handler,
    calculate_skill_gap_handler,
    create_mcp_server,
    match_job_handler,
    retrieve_knowledge_handler,
)
from app.rag.embeddings import DEFAULT_EMBEDDING_MODEL, SentenceTransformerEmbeddingModel
from app.rag.retriever import RetrievedKnowledge, SemanticRetriever, create_retriever


def _resume_profile() -> ResumeAnalysis:
    return ResumeAnalysis(
        candidate_name="Sample Candidate",
        education=[],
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


def _match_result() -> JobMatchResult:
    return JobMatchResult(
        overall_match_score=50,
        matching_skills=["Python"],
        missing_skills=["SQL"],
        matching_technologies=["Django"],
        missing_technologies=["PostgreSQL"],
        experience_match="Experience requirement not specified",
        education_match="Education requirement not specified",
        matching_keywords=["Python"],
        strengths=["Matches Python"],
        weaknesses=["Missing SQL"],
        recommendations=["Build SQL experience"],
    )


def _skill_gap_result() -> SkillGapResult:
    return SkillGapResult(
        overall_skill_gap_score=30,
        matched_skills=["Python"],
        missing_required_skills=["SQL"],
        missing_preferred_skills=[],
        missing_technologies=[],
        skill_priorities=[],
        learning_recommendations=["Practice SQL"],
        strengths=["Has Python"],
        summary="The candidate has a small skill gap.",
    )


class MCPAdapterTest(unittest.TestCase):
    def test_server_module_and_four_tool_definitions_are_importable(self) -> None:
        expected_names = (
            "retrieve_knowledge",
            "analyze_resume",
            "match_job",
            "calculate_skill_gap",
        )

        self.assertEqual(MCP_TOOL_NAMES, expected_names)
        self.assertEqual(tuple(MCP_TOOL_HANDLERS), expected_names)
        for handler in MCP_TOOL_HANDLERS.values():
            self.assertTrue(handler.__doc__)
            self.assertTrue(get_type_hints(handler))

    def test_handlers_delegate_to_existing_internal_tools(self) -> None:
        resume = _resume_profile()
        job = _job_profile()
        match = _match_result()
        gap = _skill_gap_result()
        retrieved = [
            RetrievedKnowledge(
                topic="Django",
                category="Frameworks",
                content="Django is a Python web framework.",
                keywords=["Python", "web framework"],
                score=0.9,
            )
        ]

        with (
            patch(
                "app.mcp.server.internal_retrieve_knowledge",
                return_value=retrieved,
            ) as retrieve_tool,
            patch(
                "app.mcp.server.internal_analyze_resume",
                return_value=resume,
            ) as resume_tool,
            patch(
                "app.mcp.server.internal_match_job",
                return_value=match,
            ) as match_tool,
            patch(
                "app.mcp.server.internal_calculate_skill_gap",
                return_value=gap,
            ) as gap_tool,
        ):
            self.assertIs(
                retrieve_knowledge_handler("Python web framework", top_k=2),
                retrieved,
            )
            self.assertIs(analyze_resume_handler("Generic resume text"), resume)
            self.assertIs(match_job_handler(resume, job), match)
            self.assertIs(
                calculate_skill_gap_handler(
                    candidate_skills=["Python"],
                    job_required_skills=["SQL"],
                ),
                gap,
            )

        retrieve_tool.assert_called_once_with(
            query="Python web framework",
            top_k=2,
        )
        resume_tool.assert_called_once_with(resume_text="Generic resume text")
        match_tool.assert_called_once_with(
            candidate_profile=resume,
            job_profile=job,
        )
        gap_tool.assert_called_once_with(
            candidate_skills=["Python"],
            job_required_skills=["SQL"],
            job_preferred_skills=None,
            job_technologies=None,
        )

    def test_handlers_annotate_structured_inputs_and_outputs(self) -> None:
        expected_outputs = {
            "retrieve_knowledge": list[RetrievedKnowledge],
            "analyze_resume": ResumeAnalysis,
            "match_job": JobMatchResult,
            "calculate_skill_gap": SkillGapResult,
        }

        for name, handler in MCP_TOOL_HANDLERS.items():
            with self.subTest(tool=name):
                self.assertEqual(get_type_hints(handler)["return"], expected_outputs[name])
                self.assertTrue(
                    all(
                        parameter.annotation
                        for parameter in inspect.signature(handler).parameters.values()
                    )
                )


class MCPRuntimeTest(unittest.IsolatedAsyncioTestCase):
    async def _create_server_or_skip(self):
        try:
            return create_mcp_server()
        except RuntimeError as error:
            self.skipTest(f"MCP runtime unavailable: {error}")

    async def test_sdk_publishes_tool_names_descriptions_and_schemas(self) -> None:
        server = await self._create_server_or_skip()
        tool_definitions = await server.list_tools()
        self.assertEqual(
            {tool.name for tool in tool_definitions},
            set(MCP_TOOL_NAMES),
        )
        for tool in tool_definitions:
            with self.subTest(tool=tool.name):
                wire_schema = tool.model_dump(by_alias=True)
                self.assertTrue(wire_schema["description"])
                self.assertTrue(wire_schema["inputSchema"]["properties"])
                self.assertIsNotNone(wire_schema["outputSchema"])

    async def test_semantic_retrieval_is_exposed_through_mcp(self) -> None:
        server = await self._create_server_or_skip()
        try:
            from mcp import Client
        except ImportError as error:
            self.skipTest(f"MCP client runtime unavailable: {error}")

        retrievers = []

        def configured_retriever():
            retriever = create_retriever()
            retrievers.append(retriever)
            return retriever

        with (
            patch.dict(
                os.environ,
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
            async with Client(server) as client:
                result = await client.call_tool(
                    "retrieve_knowledge",
                    {"query": "Python web framework", "top_k": 3},
                )

        if not retrievers or not isinstance(retrievers[0], SemanticRetriever):
            fallback_reason = (
                getattr(retrievers[0], "fallback_reason", None)
                if retrievers
                else "retriever was not constructed"
            )
            self.skipTest(
                "Local semantic model unavailable; MCP retrieval did not use "
                f"SemanticRetriever ({fallback_reason or 'no fallback reason reported'})"
            )

        self.assertIsInstance(
            retrievers[0].embedding_model,
            SentenceTransformerEmbeddingModel,
        )
        self.assertFalse(result.is_error)
        self.assertIsInstance(result.structured_content, dict)
        retrieved = result.structured_content["result"]
        self.assertIn("Django", [item["topic"] for item in retrieved])


if __name__ == "__main__":
    unittest.main()
