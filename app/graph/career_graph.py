"""LangGraph workflow for career analysis."""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from app.agents.career_agent import CareerAgent, CareerAnalysis


class CareerGraphState(TypedDict, total=False):
    """State passed between the career analysis workflow nodes."""

    job_description: str
    career_analysis: CareerAnalysis


def build_career_graph(model=None):
    """Build a simple graph that analyzes one job description."""
    career_agent = CareerAgent(model=model)

    def analyze_job(state: CareerGraphState) -> CareerGraphState:
        analysis = career_agent.analyze(state["job_description"])
        return {"career_analysis": analysis}

    workflow = StateGraph(CareerGraphState)
    workflow.add_node("analyze_job", analyze_job)
    workflow.add_edge(START, "analyze_job")
    workflow.add_edge("analyze_job", END)
    return workflow.compile()


def analyze_job_description(job_description: str, model=None) -> CareerAnalysis:
    """Convenience function to run the career graph for a job description."""
    graph = build_career_graph(model=model)
    result = graph.invoke({"job_description": job_description})
    return CareerAnalysis.model_validate(result["career_analysis"])
