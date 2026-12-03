"""LangGraph workflow for deterministic interview preparation."""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from app.agents.interview_agent import InterviewAgent, InterviewPreparation
from app.agents.job_matching_agent import JobMatchResult
from app.agents.job_research_agent import JobResearch
from app.agents.resume_analyzer_agent import ResumeAnalysis
from app.agents.skill_gap_agent import SkillGapResult
from app.rag.retriever import RetrievedKnowledge


class InterviewGraphState(TypedDict, total=False):
    """State passed through the interview-preparation workflow."""

    candidate_profile: ResumeAnalysis
    job_profile: JobResearch
    skill_gap: SkillGapResult
    job_match: JobMatchResult
    retrieved_knowledge: list[RetrievedKnowledge]
    interview_preparation: InterviewPreparation


def build_interview_graph():
    """Build a LangGraph workflow for interview preparation."""
    interview_agent = InterviewAgent()

    def prepare_interview(state: InterviewGraphState) -> InterviewGraphState:
        preparation = interview_agent.prepare(
            candidate=state.get("candidate_profile"),
            job=state.get("job_profile"),
            skill_gap=state.get("skill_gap"),
            job_match=state.get("job_match"),
            retrieved_knowledge=state.get("retrieved_knowledge", []),
        )
        return {"interview_preparation": preparation}

    def retrieve_interview_knowledge(
        state: InterviewGraphState,
    ) -> InterviewGraphState:
        retrieved_knowledge = interview_agent.retrieve_knowledge(
            candidate=state.get("candidate_profile"),
            job=state.get("job_profile"),
            skill_gap=state.get("skill_gap"),
        )
        return {"retrieved_knowledge": retrieved_knowledge}

    workflow = StateGraph(InterviewGraphState)
    workflow.add_node("rag_retrieval", retrieve_interview_knowledge)
    workflow.add_node("prepare_interview", prepare_interview)
    workflow.add_edge(START, "rag_retrieval")
    workflow.add_edge("rag_retrieval", "prepare_interview")
    workflow.add_edge("prepare_interview", END)
    return workflow.compile()


def prepare_interview(
    candidate_profile: ResumeAnalysis | None = None,
    job_profile: JobResearch | None = None,
    skill_gap: SkillGapResult | None = None,
    job_match: JobMatchResult | None = None,
) -> InterviewPreparation:
    """Convenience function to run interview preparation."""
    graph = build_interview_graph()
    result = graph.invoke(
        {
            "candidate_profile": candidate_profile,
            "job_profile": job_profile,
            "skill_gap": skill_gap,
            "job_match": job_match,
        }
    )
    return InterviewPreparation.model_validate(result["interview_preparation"])
