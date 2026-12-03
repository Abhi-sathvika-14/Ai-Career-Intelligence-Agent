"""LangGraph workflow for job research."""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from app.agents.job_research_agent import JobResearch, JobResearchAgent


class JobResearchGraphState(TypedDict, total=False):
    """State passed through the job research workflow."""

    job_posting: str
    job_research: JobResearch


def build_job_research_graph(model=None):
    """Build a simple graph that researches one job posting."""
    job_research_agent = JobResearchAgent(model=model)

    def research_job(state: JobResearchGraphState) -> JobResearchGraphState:
        research = job_research_agent.analyze(state["job_posting"])
        return {"job_research": research}

    workflow = StateGraph(JobResearchGraphState)
    workflow.add_node("research_job", research_job)
    workflow.add_edge(START, "research_job")
    workflow.add_edge("research_job", END)
    return workflow.compile()


def research_job(job_posting: str, model=None) -> JobResearch:
    """Convenience function to run the job research graph."""
    graph = build_job_research_graph(model=model)
    result = graph.invoke({"job_posting": job_posting})
    return JobResearch.model_validate(result["job_research"])
