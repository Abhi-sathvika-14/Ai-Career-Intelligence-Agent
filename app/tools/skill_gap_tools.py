"""Skill-gap analysis tool wrappers."""

from app.agents.skill_gap_agent import SkillGapResult
from app.graph.skill_gap_graph import analyze_skill_gap


def _validate_skill_list(name: str, skills: list[str] | None) -> None:
    """Validate a list passed to the existing skill-gap graph."""
    if skills is None:
        return
    if not isinstance(skills, list):
        raise TypeError(f"{name} must be a list of strings or None")
    if any(not isinstance(skill, str) for skill in skills):
        raise TypeError(f"{name} must contain only strings")


def calculate_skill_gap(
    candidate_skills: list[str] | None = None,
    job_required_skills: list[str] | None = None,
    job_preferred_skills: list[str] | None = None,
    job_technologies: list[str] | None = None,
) -> SkillGapResult:
    """Calculate candidate gaps against structured job skill requirements.

    Args:
        candidate_skills: Skills and technologies listed for the candidate.
        job_required_skills: Skills required by the job.
        job_preferred_skills: Optional preferred skills for the job.
        job_technologies: Technologies used by the job.

    Returns:
        The existing structured SkillGapResult. Missing lists are treated as
        empty, matching the existing Skill Gap graph behavior.

    Raises:
        TypeError: If an input is not a list of strings or None.
    """
    inputs = {
        "candidate_skills": candidate_skills,
        "job_required_skills": job_required_skills,
        "job_preferred_skills": job_preferred_skills,
        "job_technologies": job_technologies,
    }
    for name, skills in inputs.items():
        _validate_skill_list(name, skills)

    return analyze_skill_gap(
        candidate_skills=candidate_skills,
        job_required_skills=job_required_skills,
        job_preferred_skills=job_preferred_skills,
        job_technologies=job_technologies,
    )
