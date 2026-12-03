"""Deterministic Skill Gap Agent using Pydantic."""

from typing import Iterable

from pydantic import BaseModel, Field


class SkillPriority(BaseModel):
    """One missing item and its learning priority."""

    skill: str
    priority: str = Field(pattern="^(High|Medium|Low)$")


class SkillGapResult(BaseModel):
    """Structured comparison of candidate skills and job requirements."""

    overall_skill_gap_score: int = Field(ge=0, le=100)
    matched_skills: list[str]
    missing_required_skills: list[str]
    missing_preferred_skills: list[str]
    missing_technologies: list[str]
    skill_priorities: list[SkillPriority]
    learning_recommendations: list[str]
    strengths: list[str]
    summary: str


def _normalize(items: Iterable[str] | None) -> list[str]:
    """Clean items and remove duplicates case-insensitively."""
    normalized: dict[str, str] = {}
    for item in items or []:
        cleaned = item.strip()
        if cleaned:
            normalized.setdefault(cleaned.lower(), cleaned)
    return list(normalized.values())


def _overlap(candidate_items: Iterable[str], job_items: Iterable[str]) -> tuple[list[str], list[str]]:
    """Return matched and missing items while ignoring case differences."""
    candidate = {item.lower(): item for item in _normalize(candidate_items)}
    job = _normalize(job_items)
    matched = [item for item in job if item.lower() in candidate]
    missing = [item for item in job if item.lower() not in candidate]
    return matched, missing


class SkillGapAgent:
    """Compares candidate skills with required, preferred, and technology needs."""

    def analyze(
        self,
        candidate_skills: Iterable[str] | None = None,
        job_required_skills: Iterable[str] | None = None,
        job_preferred_skills: Iterable[str] | None = None,
        job_technologies: Iterable[str] | None = None,
    ) -> SkillGapResult:
        candidate = _normalize(candidate_skills)
        required = _normalize(job_required_skills)
        preferred = _normalize(job_preferred_skills)
        technologies = _normalize(job_technologies)

        matched_required, missing_required = _overlap(candidate, required)
        matched_preferred, missing_preferred = _overlap(candidate, preferred)
        matched_technologies, missing_technologies = _overlap(candidate, technologies)

        matched_skills = _normalize(
            matched_required + matched_preferred + matched_technologies
        )

        # This is a gap score: 0 means no gap and 100 means the largest gap.
        required_gap = (
            len(missing_required) / len(required) * 70 if required else 0
        )
        preferred_gap = (
            len(missing_preferred) / len(preferred) * 15 if preferred else 0
        )
        technology_gap = (
            len(missing_technologies) / len(technologies) * 15
            if technologies
            else 0
        )
        gap_score = int(round(required_gap + preferred_gap + technology_gap))
        gap_score = max(0, min(100, gap_score))

        priorities_by_skill: dict[str, SkillPriority] = {}
        for skill in missing_required:
            priorities_by_skill[skill.lower()] = SkillPriority(
                skill=skill, priority="High"
            )
        for skill in missing_preferred:
            current = priorities_by_skill.get(skill.lower())
            if current is None:
                priorities_by_skill[skill.lower()] = SkillPriority(
                    skill=skill, priority="Medium"
                )
        for skill in missing_technologies:
            if skill.lower() not in priorities_by_skill:
                priorities_by_skill[skill.lower()] = SkillPriority(
                    skill=skill, priority="Low"
                )
        priorities = list(priorities_by_skill.values())

        recommendations: list[str] = []
        for item in priorities:
            recommendations.append(
                f"Learn {item.skill} through a focused course and a small project "
                f"(priority: {item.priority})."
            )

        strengths: list[str] = []
        if matched_required:
            strengths.append(
                "Has required skills: " + ", ".join(matched_required)
            )
        if matched_preferred:
            strengths.append(
                "Has preferred skills: " + ", ".join(matched_preferred)
            )
        if matched_technologies:
            strengths.append(
                "Has job technologies: " + ", ".join(matched_technologies)
            )
        if not strengths:
            strengths.append("No directly matched skills were provided")

        if gap_score == 0:
            summary = "The candidate's listed skills cover the job requirements."
        elif gap_score <= 30:
            summary = "The candidate has a small skill gap."
        elif gap_score <= 70:
            summary = "The candidate has a moderate skill gap."
        else:
            summary = "The candidate has a significant skill gap."

        return SkillGapResult(
            overall_skill_gap_score=gap_score,
            matched_skills=matched_skills,
            missing_required_skills=missing_required,
            missing_preferred_skills=missing_preferred,
            missing_technologies=missing_technologies,
            skill_priorities=priorities,
            learning_recommendations=recommendations,
            strengths=strengths,
            summary=summary,
        )
