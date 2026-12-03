"""Deterministic Job Matching Agent using Pydantic and LangGraph-compatible models."""

import re
from typing import Iterable

from pydantic import BaseModel, Field

from app.agents.job_research_agent import JobResearch
from app.agents.resume_analyzer_agent import ResumeAnalysis


class JobMatchResult(BaseModel):
    """Explainable comparison result between a resume and a job posting."""

    overall_match_score: int = Field(ge=0, le=100)
    matching_skills: list[str]
    missing_skills: list[str]
    matching_technologies: list[str]
    missing_technologies: list[str]
    experience_match: str
    education_match: str
    matching_keywords: list[str]
    strengths: list[str]
    weaknesses: list[str]
    recommendations: list[str]


def _normalize_items(items: Iterable[str]) -> list[str]:
    """Normalize, remove duplicates, and preserve a stable display order."""
    normalized: dict[str, str] = {}
    for item in items:
        cleaned = item.strip()
        if cleaned:
            normalized.setdefault(cleaned.lower(), cleaned)
    return list(normalized.values())


def _overlap(candidate_items: Iterable[str], job_items: Iterable[str]) -> tuple[list[str], list[str]]:
    """Return matching and missing items using case-insensitive comparison."""
    candidate = {item.lower(): item for item in _normalize_items(candidate_items)}
    job = _normalize_items(job_items)
    matching = [item for item in job if item.lower() in candidate]
    missing = [item for item in job if item.lower() not in candidate]
    return matching, missing


def _extract_years(text: str) -> int | None:
    """Extract a year requirement or experience year mentioned in text."""
    matches = re.findall(r"(\d+(?:\.\d+)?)\s*(?:\+?\s*(?:years?|yrs?))", text.lower())
    if not matches:
        return None
    return max(int(float(match)) for match in matches)


def _candidate_years(resume: ResumeAnalysis) -> int | None:
    """Best-effort candidate experience extraction from structured resume fields."""
    experience_text = " ".join(resume.experience)
    return _extract_years(experience_text)


class JobMatchingAgent:
    """Compares one ResumeAnalysis with one JobResearch deterministically."""

    def match(self, resume: ResumeAnalysis, job: JobResearch) -> JobMatchResult:
        candidate_skills = _normalize_items(
            resume.technical_skills
            + resume.programming_languages
            + resume.frameworks_and_libraries
            + resume.databases
            + resume.tools_and_technologies
            + resume.important_keywords
        )
        job_skills = _normalize_items(job.required_skills + job.preferred_skills)
        matching_skills, missing_skills = _overlap(candidate_skills, job_skills)

        candidate_technologies = _normalize_items(
            resume.technical_skills
            + resume.programming_languages
            + resume.frameworks_and_libraries
            + resume.databases
            + resume.tools_and_technologies
            + resume.important_keywords
        )
        matching_technologies, missing_technologies = _overlap(
            candidate_technologies, job.technologies
        )

        matching_keywords, _ = _overlap(resume.important_keywords, job.important_keywords)

        # Deterministic 100-point explanation:
        # 50 required-skill points, 25 technology points, 15 experience points,
        # and 10 education points.
        job_required_skills = _normalize_items(job.required_skills)
        if job_required_skills:
            matched_required, missing_required = _overlap(
                candidate_skills, job_required_skills
            )
            skill_score = 50 * len(matched_required) / len(job_required_skills)
            missing_skills = _normalize_items(missing_required)
            matching_skills = _normalize_items(matched_required)
        else:
            skill_score = 0

        if job.technologies:
            technology_score = (
                25 * len(matching_technologies) / len(_normalize_items(job.technologies))
            )
        else:
            technology_score = 0

        job_years = _extract_years(job.experience_required)
        candidate_years = _candidate_years(resume)
        if job_years is None:
            experience_match = "Experience requirement not specified"
            experience_score = 0
        elif candidate_years is None:
            experience_match = "Candidate experience could not be verified"
            experience_score = 0
        elif candidate_years >= job_years:
            experience_match = f"Candidate has at least {job_years} years"
            experience_score = 15
        else:
            experience_match = f"Candidate has less than the required {job_years} years"
            experience_score = round(15 * candidate_years / job_years)

        if not job.education_requirements:
            education_match = "Education requirement not specified"
            education_score = 0
        elif resume.education:
            job_education = " ".join(job.education_requirements).lower()
            resume_education = " ".join(resume.education).lower()
            degree_terms = ("bachelor", "master", "phd", "doctorate", "associate", "diploma")
            required_term = next(
                (term for term in degree_terms if term in job_education),
                None,
            )
            education_aliases = {
                "bachelor": ("bachelor", "bsc", "bs", "b."),
                "master": ("master", "msc", "ms", "m."),
                "phd": ("phd", "doctorate"),
                "doctorate": ("doctorate", "phd"),
                "associate": ("associate", "aas"),
                "diploma": ("diploma",),
            }
            required_aliases = education_aliases.get(required_term, (required_term,))
            if required_term is None or any(
                alias in resume_education for alias in required_aliases
            ):
                education_match = "Candidate education appears to align"
                education_score = 10
            else:
                education_match = "Candidate education does not clearly list the required degree"
                education_score = 3
        else:
            education_match = "Candidate education could not be verified"
            education_score = 0

        # Missing required information should not turn an otherwise known match
        # into an artificial perfect score.
        overall_score = int(
            round(skill_score + technology_score + experience_score + education_score)
        )
        overall_score = max(0, min(100, overall_score))

        strengths: list[str] = []
        if matching_skills:
            strengths.append("Matches required skills: " + ", ".join(matching_skills))
        if matching_technologies:
            strengths.append(
                "Matches job technologies: " + ", ".join(matching_technologies)
            )
        if experience_score == 15:
            strengths.append("Experience requirement is met")
        if education_score == 10:
            strengths.append("Education requirement is met or not specified")

        weaknesses: list[str] = []
        if missing_skills:
            weaknesses.append("Missing required skills: " + ", ".join(missing_skills))
        if missing_technologies:
            weaknesses.append(
                "Missing job technologies: " + ", ".join(missing_technologies)
            )
        if experience_score < 15:
            weaknesses.append(experience_match)
        if education_score < 10:
            weaknesses.append(education_match)

        recommendations: list[str] = []
        if missing_skills:
            recommendations.append(
                "Build practical evidence for: " + ", ".join(missing_skills)
            )
        if missing_technologies:
            recommendations.append(
                "Gain hands-on exposure to: " + ", ".join(missing_technologies)
            )
        if experience_score < 15:
            recommendations.append(
                "Highlight relevant projects or years of professional experience"
            )
        if education_score < 10:
            recommendations.append("Clarify education and certification information")
        if not recommendations:
            recommendations.append("Tailor the resume to emphasize existing overlaps")

        return JobMatchResult(
            overall_match_score=overall_score,
            matching_skills=matching_skills,
            missing_skills=missing_skills,
            matching_technologies=matching_technologies,
            missing_technologies=missing_technologies,
            experience_match=experience_match,
            education_match=education_match,
            matching_keywords=matching_keywords,
            strengths=strengths,
            weaknesses=weaknesses,
            recommendations=recommendations,
        )
