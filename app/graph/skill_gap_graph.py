"""LangGraph workflow for deterministic skill-gap analysis."""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from app.agents.skill_gap_agent import SkillGapAgent, SkillGapResult


class SkillGapGraphState(TypedDict, total=False):
    """State passed through the skill-gap workflow."""

    candidate_skills: list[str]
    job_required_skills: list[str]
    job_preferred_skills: list[str]
    job_technologies: list[str]
    skill_gap: SkillGapResult


def build_skill_gap_graph():
    """Build a LangGraph workflow for one skill-gap comparison."""
    skill_gap_agent = SkillGapAgent()

    def analyze_skill_gap(state: SkillGapGraphState) -> SkillGapGraphState:
        result = skill_gap_agent.analyze(
            candidate_skills=state.get("candidate_skills", []),
            job_required_skills=state.get("job_required_skills", []),
            job_preferred_skills=state.get("job_preferred_skills", []),
            job_technologies=state.get("job_technologies", []),
        )
        return {"skill_gap": result}

    workflow = StateGraph(SkillGapGraphState)
    workflow.add_node("analyze_skill_gap", analyze_skill_gap)
    workflow.add_edge(START, "analyze_skill_gap")
    workflow.add_edge("analyze_skill_gap", END)
    return workflow.compile()


def analyze_skill_gap(
    candidate_skills: list[str] | None = None,
    job_required_skills: list[str] | None = None,
    job_preferred_skills: list[str] | None = None,
    job_technologies: list[str] | None = None,
) -> SkillGapResult:
    """Convenience function to run the skill-gap graph."""
    graph = build_skill_gap_graph()
    result = graph.invoke(
        {
            "candidate_skills": candidate_skills or [],
            "job_required_skills": job_required_skills or [],
            "job_preferred_skills": job_preferred_skills or [],
            "job_technologies": job_technologies or [],
        }
    )
    return SkillGapResult.model_validate(result["skill_gap"])
