"""Job research API routes."""

from fastapi import APIRouter
from pydantic import BaseModel, ValidationInfo, field_validator

from app.agents.job_research_agent import JobResearch
from app.api.validation import validate_nonblank_text

router = APIRouter(
    prefix="/api/v1/job",
    tags=["Job Research"],
)


class JobResearchRequest(BaseModel):
    """Request body for researching a job posting."""

    job_posting: str

    @field_validator("job_posting")
    @classmethod
    def validate_job_posting(cls, value: str, info: ValidationInfo) -> str:
        """Reject job postings that contain no non-whitespace characters."""
        return validate_nonblank_text(value, info.field_name or "job_posting")


def run_job_research(job_posting: str) -> JobResearch:
    """Run the existing job research graph without importing it at startup."""
    from app.graph.job_research_graph import research_job

    return research_job(job_posting)


@router.post(
    "/research",
    response_model=JobResearch,
    summary="Research a job posting",
)
def research_job_endpoint(request: JobResearchRequest) -> JobResearch:
    """Research a job posting using the existing workflow."""
    return run_job_research(request.job_posting)
