"""MCP 2.3.0 server adapter for the existing local tool layer."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import Field

from app.agents.job_matching_agent import JobMatchResult
from app.agents.job_research_agent import JobResearch
from app.agents.resume_analyzer_agent import ResumeAnalysis
from app.agents.skill_gap_agent import SkillGapResult
from app.rag.retriever import RetrievedKnowledge
from app.tools.job_matching_tools import match_job as internal_match_job
from app.tools.knowledge_tools import retrieve_knowledge as internal_retrieve_knowledge
from app.tools.resume_tools import analyze_resume as internal_analyze_resume
from app.tools.skill_gap_tools import calculate_skill_gap as internal_calculate_skill_gap

if TYPE_CHECKING:
    from mcp.server import MCPServer


def retrieve_knowledge_handler(
    query: Annotated[str, Field(description="Natural-language query for local career knowledge.")],
    top_k: Annotated[int, Field(description="Maximum number of results to return.")] = 3,
) -> list[RetrievedKnowledge]:
    """Search the local knowledge base and return relevant topics with scores."""
    return internal_retrieve_knowledge(query=query, top_k=top_k)


def analyze_resume_handler(
    resume_text: Annotated[str, Field(description="Resume text to analyze.")],
) -> ResumeAnalysis:
    """Analyze resume text and return the existing structured candidate profile."""
    return internal_analyze_resume(resume_text=resume_text)


def match_job_handler(
    candidate_profile: Annotated[
        ResumeAnalysis,
        Field(description="Structured candidate profile produced by resume analysis."),
    ],
    job_profile: Annotated[
        JobResearch,
        Field(description="Structured target-job profile produced by job research."),
    ],
) -> JobMatchResult:
    """Compare existing structured candidate and job profiles."""
    return internal_match_job(
        candidate_profile=candidate_profile,
        job_profile=job_profile,
    )


def calculate_skill_gap_handler(
    candidate_skills: Annotated[
        list[str] | None,
        Field(description="Candidate skills and technologies."),
    ] = None,
    job_required_skills: Annotated[
        list[str] | None,
        Field(description="Skills required by the target job."),
    ] = None,
    job_preferred_skills: Annotated[
        list[str] | None,
        Field(description="Optional preferred skills for the target job."),
    ] = None,
    job_technologies: Annotated[
        list[str] | None,
        Field(description="Technologies used by the target job."),
    ] = None,
) -> SkillGapResult:
    """Compare candidate and job skills, returning the existing structured gap."""
    return internal_calculate_skill_gap(
        candidate_skills=candidate_skills,
        job_required_skills=job_required_skills,
        job_preferred_skills=job_preferred_skills,
        job_technologies=job_technologies,
    )


MCP_TOOL_HANDLERS: dict[str, Callable[..., Any]] = {
    "retrieve_knowledge": retrieve_knowledge_handler,
    "analyze_resume": analyze_resume_handler,
    "match_job": match_job_handler,
    "calculate_skill_gap": calculate_skill_gap_handler,
}
MCP_TOOL_NAMES = tuple(MCP_TOOL_HANDLERS)


def create_mcp_server() -> MCPServer:
    """Create the MCP server and register the existing local tools.

    The SDK import is delayed so this adapter module remains importable when
    the platform blocks a native dependency required by the MCP runtime.

    Raises:
        RuntimeError: If the installed MCP SDK cannot be imported.
    """
    try:
        from mcp.server import MCPServer
    except ImportError as error:
        raise RuntimeError(
            f"MCP 2.3.0 runtime could not be imported: {error}"
        ) from error

    server = MCPServer(
        name="ai-career-agent",
        title="AI Career Intelligence & Job Matching Agent",
        description="Local tools for career analysis, job matching, skill gaps, and knowledge retrieval.",
    )
    for name, handler in MCP_TOOL_HANDLERS.items():
        server.tool(
            name=name,
            description=handler.__doc__ or name,
            structured_output=True,
        )(handler)

    return server


def run_server() -> None:
    """Run the MCP server using the SDK's stdio transport."""
    create_mcp_server().run(transport="stdio")


if __name__ == "__main__":
    run_server()
