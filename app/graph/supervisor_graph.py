"""LangGraph supervisor for the deterministic career-analysis workflow."""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from app.agents.career_agent import CareerAnalysis
from app.agents.interview_agent import InterviewAgent, InterviewPreparation
from app.agents.job_matching_agent import JobMatchingAgent, JobMatchResult
from app.agents.job_research_agent import JobResearch
from app.agents.resume_analyzer_agent import ResumeAnalysis
from app.agents.skill_gap_agent import SkillGapAgent, SkillGapResult
from app.graph.career_graph import analyze_job_description
from app.graph.job_research_graph import research_job
from app.graph.resume_graph import analyze_resume
from app.rag.retriever import RetrievedKnowledge


class CareerWorkflowState(TypedDict, total=False):
    """Shared state passed through the complete career workflow."""

    resume_text: str
    job_description: str
    resume_analysis: ResumeAnalysis
    career_analysis: CareerAnalysis
    job_research: JobResearch
    job_matching: JobMatchResult
    skill_gap: SkillGapResult
    retrieved_knowledge: list[RetrievedKnowledge]
    interview_preparation: InterviewPreparation
    routing_decision: str
    workflow_reason: str
    errors: list[str]
    workflow_status: str


class CareerWorkflowResult(BaseModel):
    """Final structured result returned by the Supervisor."""

    candidate_profile: ResumeAnalysis | None
    job_profile: JobResearch | None
    career_analysis: CareerAnalysis | None
    job_match: JobMatchResult | None
    skill_gap: SkillGapResult | None
    interview_preparation: InterviewPreparation | None
    routing_decision: str | None
    workflow_reason: str | None
    workflow_status: str
    errors: list[str]


def build_supervisor_graph(
    resume_model=None,
    career_model=None,
    job_research_model=None,
):
    """Build the complete five-agent Supervisor workflow."""
    interview_agent = InterviewAgent()

    def validate_inputs(state: CareerWorkflowState) -> CareerWorkflowState:
        errors: list[str] = []
        if not state.get("resume_text", "").strip():
            errors.append("Resume text is missing")
        if not state.get("job_description", "").strip():
            errors.append("Job description is missing")

        return {
            "errors": errors,
            "workflow_status": "failed" if errors else "in_progress",
        }

    def has_required_inputs(state: CareerWorkflowState) -> str:
        return "failed" if state.get("errors") else "continue"

    def analyze_resume_node(state: CareerWorkflowState) -> CareerWorkflowState:
        result = analyze_resume(state["resume_text"], model=resume_model)
        return {"resume_analysis": result}

    def analyze_career_node(state: CareerWorkflowState) -> CareerWorkflowState:
        result = analyze_job_description(
            state["job_description"], model=career_model
        )
        return {"career_analysis": result}

    def research_job_node(state: CareerWorkflowState) -> CareerWorkflowState:
        result = research_job(state["job_description"], model=job_research_model)
        return {"job_research": result}

    def match_job_node(state: CareerWorkflowState) -> CareerWorkflowState:
        result = JobMatchingAgent().match(
            state["resume_analysis"], state["job_research"]
        )
        return {"job_matching": result}

    def route_after_matching(state: CareerWorkflowState) -> str:
        score = state["job_matching"].overall_match_score
        if score >= 70:
            return "strong_match"
        return "needs_improvement"

    def record_strong_match(state: CareerWorkflowState) -> CareerWorkflowState:
        score = state["job_matching"].overall_match_score
        return {
            "routing_decision": "STRONG_MATCH",
            "workflow_reason": (
                f"Match score is {score}/100; proceed with normal skill-gap "
                "and interview preparation."
            ),
        }

    def record_needs_improvement(state: CareerWorkflowState) -> CareerWorkflowState:
        score = state["job_matching"].overall_match_score
        return {
            "routing_decision": "NEEDS_IMPROVEMENT",
            "workflow_reason": (
                f"Match score is {score}/100; emphasize stronger skill-gap "
                "preparation before interview preparation."
            ),
        }

    def analyze_skill_gap_node(state: CareerWorkflowState) -> CareerWorkflowState:
        resume = state["resume_analysis"]
        job = state["job_research"]
        candidate_skills = (
            resume.technical_skills
            + resume.programming_languages
            + resume.frameworks_and_libraries
            + resume.databases
            + resume.tools_and_technologies
            + resume.important_keywords
        )
        result = SkillGapAgent().analyze(
            candidate_skills=candidate_skills,
            job_required_skills=job.required_skills,
            job_preferred_skills=job.preferred_skills,
            job_technologies=job.technologies,
        )
        return {"skill_gap": result}

    def prepare_interview_node(state: CareerWorkflowState) -> CareerWorkflowState:
        result = interview_agent.prepare(
            candidate=state["resume_analysis"],
            job=state["job_research"],
            skill_gap=state["skill_gap"],
            job_match=state["job_matching"],
            retrieved_knowledge=state.get("retrieved_knowledge", []),
        )
        return {"interview_preparation": result}

    def retrieve_interview_knowledge_node(
        state: CareerWorkflowState,
    ) -> CareerWorkflowState:
        retrieved_knowledge = interview_agent.retrieve_knowledge(
            candidate=state.get("resume_analysis"),
            job=state.get("job_research"),
            skill_gap=state.get("skill_gap"),
        )
        return {"retrieved_knowledge": retrieved_knowledge}

    def finalize(state: CareerWorkflowState) -> CareerWorkflowState:
        errors = state.get("errors", [])
        status = (
            "completed"
            if not errors
            and "skill_gap" in state
            and "interview_preparation" in state
            else "failed"
        )
        return {"workflow_status": status}

    workflow = StateGraph(CareerWorkflowState)
    workflow.add_node("validate_inputs", validate_inputs)
    workflow.add_node("resume_analyzer", analyze_resume_node)
    workflow.add_node("career_analysis", analyze_career_node)
    workflow.add_node("job_research", research_job_node)
    workflow.add_node("job_matching", match_job_node)
    workflow.add_node("strong_match", record_strong_match)
    workflow.add_node("needs_improvement", record_needs_improvement)
    workflow.add_node("skill_gap", analyze_skill_gap_node)
    workflow.add_node("rag_retrieval", retrieve_interview_knowledge_node)
    workflow.add_node("interview_agent", prepare_interview_node)
    workflow.add_node("finalize", finalize)

    workflow.add_edge(START, "validate_inputs")
    workflow.add_conditional_edges(
        "validate_inputs",
        has_required_inputs,
        {
            "continue": "resume_analyzer",
            "failed": "finalize",
        },
    )
    workflow.add_edge("resume_analyzer", "career_analysis")
    workflow.add_edge("career_analysis", "job_research")
    workflow.add_edge("job_research", "job_matching")
    workflow.add_conditional_edges(
        "job_matching",
        route_after_matching,
        {
            "strong_match": "strong_match",
            "needs_improvement": "needs_improvement",
        },
    )
    workflow.add_edge("strong_match", "skill_gap")
    workflow.add_edge("needs_improvement", "skill_gap")
    workflow.add_edge("skill_gap", "rag_retrieval")
    workflow.add_edge("rag_retrieval", "interview_agent")
    workflow.add_edge("interview_agent", "finalize")
    workflow.add_edge("finalize", END)
    return workflow.compile()


def run_career_workflow(
    resume_text: str = "",
    job_description: str = "",
    resume_model=None,
    career_model=None,
    job_research_model=None,
) -> CareerWorkflowResult:
    """Run the complete Supervisor workflow and return a Pydantic result."""
    graph = build_supervisor_graph(
        resume_model=resume_model,
        career_model=career_model,
        job_research_model=job_research_model,
    )
    state = graph.invoke(
        {
            "resume_text": resume_text,
            "job_description": job_description,
            "errors": [],
        }
    )

    return CareerWorkflowResult(
        candidate_profile=state.get("resume_analysis"),
        job_profile=state.get("job_research"),
        career_analysis=state.get("career_analysis"),
        job_match=state.get("job_matching"),
        skill_gap=state.get("skill_gap"),
        interview_preparation=state.get("interview_preparation"),
        routing_decision=state.get("routing_decision"),
        workflow_reason=state.get("workflow_reason"),
        workflow_status=state.get("workflow_status", "failed"),
        errors=state.get("errors", []),
    )
