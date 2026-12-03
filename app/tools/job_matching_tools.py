"""Job-matching tool wrappers."""

from app.agents.job_matching_agent import JobMatchResult
from app.agents.job_research_agent import JobResearch
from app.agents.resume_analyzer_agent import ResumeAnalysis
from app.graph.job_matching_graph import match_resume_to_job


def match_job(
    candidate_profile: ResumeAnalysis,
    job_profile: JobResearch,
) -> JobMatchResult:
    """Compare a structured candidate profile with a structured job profile.

    Args:
        candidate_profile: Existing ResumeAnalysis result for the candidate.
        job_profile: Existing JobResearch result for the target job.

    Returns:
        The existing structured JobMatchResult.

    Raises:
        TypeError: If either profile has the wrong type.
        ValueError: If either required profile is missing.
    """
    if candidate_profile is None or job_profile is None:
        raise ValueError("candidate and job profiles are required")
    if not isinstance(candidate_profile, ResumeAnalysis):
        raise TypeError("candidate_profile must be a ResumeAnalysis")
    if not isinstance(job_profile, JobResearch):
        raise TypeError("job_profile must be a JobResearch")

    return match_resume_to_job(candidate_profile, job_profile)
