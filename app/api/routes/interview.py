"""Interview preparation API routes."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import APIRouter
from pydantic import BaseModel, model_validator

from app.agents.job_matching_agent import JobMatchResult
from app.agents.job_research_agent import JobResearch
from app.agents.resume_analyzer_agent import ResumeAnalysis
from app.agents.skill_gap_agent import SkillGapResult
from app.api.validation import validate_profile_text_fields

if TYPE_CHECKING:
    from app.agents.interview_agent import InterviewPreparation

router = APIRouter(
    prefix="/api/v1/interview",
    tags=["Interview"],
)


class InterviewPreparationRequest(BaseModel):
    """Request body matching the existing interview graph inputs."""

    candidate_profile: ResumeAnalysis | None = None
    job_profile: JobResearch | None = None
    skill_gap: SkillGapResult | None = None
    job_match: JobMatchResult | None = None

    @model_validator(mode="after")
    def validate_profile_fields(self) -> "InterviewPreparationRequest":
        """Reject blank text values in supplied structured profiles."""
        validate_profile_text_fields(
            (
                ("candidate_profile", self.candidate_profile),
                ("job_profile", self.job_profile),
                ("skill_gap", self.skill_gap),
                ("job_match", self.job_match),
            )
        )
        return self


def run_interview_preparation(
    candidate_profile: ResumeAnalysis | None,
    job_profile: JobResearch | None,
    skill_gap: SkillGapResult | None,
    job_match: JobMatchResult | None,
) -> InterviewPreparation:
    """Run the existing interview graph without importing it at API startup."""
    from app.graph.interview_graph import prepare_interview

    return prepare_interview(
        candidate_profile=candidate_profile,
        job_profile=job_profile,
        skill_gap=skill_gap,
        job_match=job_match,
    )


@router.post(
    "/prepare",
    response_model=None,
    summary="Prepare for an interview",
)
def prepare_interview_endpoint(
    request: InterviewPreparationRequest,
) -> InterviewPreparation:
    """Create interview preparation through the existing workflow."""
    return run_interview_preparation(
        candidate_profile=request.candidate_profile,
        job_profile=request.job_profile,
        skill_gap=request.skill_gap,
        job_match=request.job_match,
    )
