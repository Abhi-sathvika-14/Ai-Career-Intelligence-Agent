"""Resume analysis API routes."""

from fastapi import APIRouter
from pydantic import BaseModel, ValidationInfo, field_validator

from app.agents.resume_analyzer_agent import ResumeAnalysis
from app.api.validation import validate_nonblank_text

router = APIRouter(
    prefix="/api/v1/resume",
    tags=["Resume"],
)


class ResumeAnalysisRequest(BaseModel):
    """Request body for analyzing resume text."""

    resume_text: str

    @field_validator("resume_text")
    @classmethod
    def validate_resume_text(cls, value: str, info: ValidationInfo) -> str:
        """Reject resumes that contain no non-whitespace characters."""
        return validate_nonblank_text(value, info.field_name or "resume_text")


def run_resume_analysis(resume_text: str) -> ResumeAnalysis:
    """Run the existing resume-analysis graph without importing it at startup."""
    from app.graph.resume_graph import analyze_resume

    return analyze_resume(resume_text)


@router.post(
    "/analyze",
    response_model=ResumeAnalysis,
    summary="Analyze resume text",
)
def analyze_resume_endpoint(request: ResumeAnalysisRequest) -> ResumeAnalysis:
    """Analyze resume text using the existing resume workflow."""
    return run_resume_analysis(request.resume_text)
