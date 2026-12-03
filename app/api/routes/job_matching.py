"""Job matching API routes."""

from fastapi import APIRouter
from pydantic import BaseModel, model_validator

from app.agents.job_matching_agent import JobMatchResult
from app.agents.job_research_agent import JobResearch
from app.agents.resume_analyzer_agent import ResumeAnalysis
from app.api.validation import validate_profile_text_fields

router = APIRouter(
    prefix="/api/v1/job",
    tags=["Job Matching"],
)


class JobMatchingRequest(BaseModel):
    """Request body containing the existing graph's candidate and job inputs."""

    resume: ResumeAnalysis
    job: JobResearch

    @model_validator(mode="after")
    def validate_profile_fields(self) -> "JobMatchingRequest":
        """Reject blank text values in the structured profiles."""
        validate_profile_text_fields((("resume", self.resume), ("job", self.job)))
        return self


def run_job_matching(
    resume: ResumeAnalysis,
    job: JobResearch,
) -> JobMatchResult:
    """Run the existing job matching graph without importing it at startup."""
    from app.graph.job_matching_graph import match_resume_to_job

    return match_resume_to_job(resume=resume, job=job)


@router.post(
    "/match",
    response_model=JobMatchResult,
    summary="Match a candidate profile to a job",
)
def match_job_endpoint(request: JobMatchingRequest) -> JobMatchResult:
    """Compare the supplied candidate and job profiles using the existing workflow."""
    return run_job_matching(resume=request.resume, job=request.job)
