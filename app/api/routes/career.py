"""Career analysis API routes."""

from fastapi import APIRouter
from pydantic import BaseModel, ValidationInfo, field_validator

from app.agents.career_agent import CareerAnalysis
from app.api.validation import validate_nonblank_text

router = APIRouter(
    prefix="/api/v1/career",
    tags=["Career"],
)


class CareerAnalysisRequest(BaseModel):
    """Request body for analyzing a job description."""

    job_description: str

    @field_validator("job_description")
    @classmethod
    def validate_job_description(cls, value: str, info: ValidationInfo) -> str:
        """Reject job descriptions that contain no non-whitespace characters."""
        return validate_nonblank_text(value, info.field_name or "job_description")


def run_career_analysis(job_description: str) -> CareerAnalysis:
    """Run the existing career-analysis graph without importing it at startup."""
    from app.graph.career_graph import analyze_job_description

    return analyze_job_description(job_description)


@router.post(
    "/analyze",
    response_model=CareerAnalysis,
    summary="Analyze a job description",
)
def analyze_career_endpoint(request: CareerAnalysisRequest) -> CareerAnalysis:
    """Analyze a job description using the existing career workflow."""
    return run_career_analysis(request.job_description)
