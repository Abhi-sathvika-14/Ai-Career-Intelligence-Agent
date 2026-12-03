
"""LangGraph workflow for resume analysis."""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from app.agents.resume_analyzer_agent import ResumeAnalysis, ResumeAnalyzerAgent


class ResumeGraphState(TypedDict, total=False):
    """State passed through the resume analysis workflow."""

    resume_text: str
    resume_analysis: ResumeAnalysis


def build_resume_graph(model=None):
    """Build and compile the resume analysis workflow."""

    resume_agent = ResumeAnalyzerAgent(model=model)

    def analyze_resume(state: ResumeGraphState) -> ResumeGraphState:
        """Analyze the resume text and store the structured result."""

        resume_text = state.get("resume_text", "").strip()

        if not resume_text:
            raise ValueError("resume_text cannot be empty.")

        analysis = resume_agent.analyze(resume_text)

        if not isinstance(analysis, ResumeAnalysis):
            analysis = ResumeAnalysis.model_validate(analysis)

        return {
            "resume_analysis": analysis,
        }

    workflow = StateGraph(ResumeGraphState)

    workflow.add_node("analyze_resume", analyze_resume)
    workflow.add_edge(START, "analyze_resume")
    workflow.add_edge("analyze_resume", END)

    return workflow.compile()


def analyze_resume(resume_text: str, model=None) -> ResumeAnalysis:
    """Analyze a resume using the LangGraph workflow."""

    if not isinstance(resume_text, str) or not resume_text.strip():
        raise ValueError("resume_text cannot be empty.")

    graph = build_resume_graph(model=model)

    result = graph.invoke(
        {
            "resume_text": resume_text.strip(),
        }
    )

    resume_analysis = result.get("resume_analysis")

    if resume_analysis is None:
        raise ValueError(
            "Resume analysis was not produced by the workflow."
        )

    return ResumeAnalysis.model_validate(resume_analysis)
