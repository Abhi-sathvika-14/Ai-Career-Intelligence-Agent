"""LangGraph workflow for deterministic job matching."""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from app.agents.job_matching_agent import JobMatchingAgent, JobMatchResult
from app.agents.job_research_agent import JobResearch
from app.agents.resume_analyzer_agent import ResumeAnalysis


class JobMatchingGraphState(TypedDict, total=False):
    """State passed through the job matching workflow."""

    resume: ResumeAnalysis
    job: JobResearch
    match_result: JobMatchResult


def build_job_matching_graph():
    """Build a LangGraph workflow for one resume/job comparison."""
    job_matching_agent = JobMatchingAgent()

    def match_job(state: JobMatchingGraphState) -> JobMatchingGraphState:
        result = job_matching_agent.match(state["resume"], state["job"])
        return {"match_result": result}

    workflow = StateGraph(JobMatchingGraphState)
    workflow.add_node("match_job", match_job)
    workflow.add_edge(START, "match_job")
    workflow.add_edge("match_job", END)
    return workflow.compile()


def match_resume_to_job(
    resume: ResumeAnalysis, job: JobResearch
) -> JobMatchResult:
    """Convenience function to run deterministic resume/job matching."""
    graph = build_job_matching_graph()
    result = graph.invoke({"resume": resume, "job": job})
    return JobMatchResult.model_validate(result["match_result"])
