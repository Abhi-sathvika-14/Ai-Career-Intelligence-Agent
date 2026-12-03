"""Skill-gap analysis API routes."""

from fastapi import APIRouter
from pydantic import BaseModel, field_validator

from app.agents.skill_gap_agent import SkillGapResult
from app.api.validation import validate_nonblank_list_entries

router = APIRouter(
    prefix="/api/v1/skill-gap",
    tags=["Skill Gap"],
)


class SkillGapRequest(BaseModel):
    """Request body matching the existing skill-gap graph inputs."""

    candidate_skills: list[str] | None = None
    job_required_skills: list[str] | None = None
    job_preferred_skills: list[str] | None = None
    job_technologies: list[str] | None = None

    @field_validator(
        "candidate_skills",
        "job_required_skills",
        "job_preferred_skills",
        "job_technologies",
    )
    @classmethod
    def reject_blank_skill_values(cls, skills: list[str] | None) -> list[str] | None:
        """Reject blank skill entries while allowing omitted optional lists."""
        return validate_nonblank_list_entries(skills, "skills")


def run_skill_gap_analysis(
    candidate_skills: list[str] | None,
    job_required_skills: list[str] | None,
    job_preferred_skills: list[str] | None,
    job_technologies: list[str] | None,
) -> SkillGapResult:
    """Run the existing skill-gap graph without importing it at startup."""
    from app.graph.skill_gap_graph import analyze_skill_gap

    return analyze_skill_gap(
        candidate_skills=candidate_skills,
        job_required_skills=job_required_skills,
        job_preferred_skills=job_preferred_skills,
        job_technologies=job_technologies,
    )


@router.post(
    "",
    response_model=SkillGapResult,
    summary="Analyze candidate skill gaps",
)
def analyze_skill_gap_endpoint(request: SkillGapRequest) -> SkillGapResult:
    """Analyze skills using the existing skill-gap workflow."""
    return run_skill_gap_analysis(
        candidate_skills=request.candidate_skills,
        job_required_skills=request.job_required_skills,
        job_preferred_skills=request.job_preferred_skills,
        job_technologies=request.job_technologies,
    )
