"""Resume-analysis tool wrappers."""

from typing import Any

from app.agents.resume_analyzer_agent import ResumeAnalysis
from app.graph.resume_graph import analyze_resume as run_resume_analysis


def analyze_resume(
    resume_text: str,
    *,
    model: Any | None = None,
) -> ResumeAnalysis:
    """Analyze resume text through the existing Resume Analyzer graph.

    Args:
        resume_text: Resume content to analyze.
        model: Optional injected LangChain-compatible model, useful for offline
            execution and testing. When omitted, the existing agent
            configuration is used.

    Returns:
        The existing structured ResumeAnalysis result.

    Raises:
        TypeError: If resume_text is not a string.
        ValueError: If resume_text is empty or whitespace-only.
    """
    if not isinstance(resume_text, str):
        raise TypeError("resume_text must be a string")
    if not resume_text.strip():
        raise ValueError("resume_text must not be empty")

    return run_resume_analysis(resume_text, model=model)
