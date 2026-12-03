"""Tests for the interview preparation REST endpoint."""

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.agents.job_matching_agent import JobMatchResult
from app.agents.job_research_agent import JobResearch
from app.agents.resume_analyzer_agent import ResumeAnalysis
from app.agents.skill_gap_agent import SkillGapResult, SkillPriority
from app.api.main import app


def _candidate_profile() -> ResumeAnalysis:
    """Return a synthetic candidate profile."""
    return ResumeAnalysis(
        candidate_name="Sample Candidate",
        education=["BSc Computer Science"],
        technical_skills=["Backend development"],
        programming_languages=["Python"],
        frameworks_and_libraries=["Django"],
        databases=["PostgreSQL"],
        tools_and_technologies=["Git"],
        projects=["Inventory API"],
        certifications=[],
        experience=["Backend Developer"],
        soft_skills=["Communication"],
        missing_information=[],
        important_keywords=["Python", "Django"],
    )


def _job_profile() -> JobResearch:
    """Return a synthetic job profile."""
    return JobResearch(
        company_name="Example Systems",
        job_title="Python Developer",
        job_type="Full-time",
        location="Remote",
        experience_required="2 years",
        education_requirements=["BSc Computer Science"],
        required_skills=["Python", "SQL"],
        preferred_skills=["Docker"],
        responsibilities=["Build backend services"],
        technologies=["Django", "PostgreSQL"],
        important_keywords=["Python", "Django"],
        salary_information="Not specified",
        application_information="Not specified",
        missing_information=[],
    )


def _skill_gap() -> SkillGapResult:
    """Return a synthetic skill-gap result."""
    return SkillGapResult(
        overall_skill_gap_score=40,
        matched_skills=["Python", "Django"],
        missing_required_skills=["SQL"],
        missing_preferred_skills=["Docker"],
        missing_technologies=["PostgreSQL"],
        skill_priorities=[SkillPriority(skill="SQL", priority="High")],
        learning_recommendations=["Practice SQL."],
        strengths=["Has required skills: Python"],
        summary="The candidate has a moderate skill gap.",
    )


def _job_match() -> JobMatchResult:
    """Return a synthetic job-match result."""
    return JobMatchResult(
        overall_match_score=70,
        matching_skills=["Python"],
        missing_skills=["SQL"],
        matching_technologies=["Django"],
        missing_technologies=["PostgreSQL"],
        experience_match="Candidate has less than the required 2 years",
        education_match="Candidate education appears to align",
        matching_keywords=["Python"],
        strengths=["Matches required skills: Python"],
        weaknesses=["Missing required skills: SQL"],
        recommendations=["Build practical evidence for SQL"],
    )


def _interview_preparation() -> dict[str, object]:
    """Return a synthetic structured interview-preparation result."""
    question = {
        "question": "How would you design a Django API?",
        "category": "Technical",
        "difficulty": "Medium",
        "reason": "Django is a target technology.",
    }
    return {
        "role": "Python Developer",
        "technical_questions": [question],
        "hr_questions": [
            {
                "question": "Why are you interested in this role?",
                "category": "HR",
                "difficulty": "Easy",
                "reason": "Assesses role motivation.",
            }
        ],
        "project_questions": [
            {
                "question": "What decisions did you make in the Inventory API project?",
                "category": "Project",
                "difficulty": "Medium",
                "reason": "The project is in the candidate profile.",
            }
        ],
        "skill_gap_questions": [
            {
                "question": "How would you apply SQL in this role?",
                "category": "Skill Gap",
                "difficulty": "Hard",
                "reason": "SQL is a missing required skill.",
            }
        ],
        "preparation_topics": ["Python", "Django", "SQL"],
        "recommended_focus_areas": ["Required skills: SQL"],
        "retrieved_topics": ["Django"],
    }


class InterviewAPITest(unittest.TestCase):
    """Exercise request validation and interview workflow delegation."""

    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_valid_request_returns_structured_result_and_uses_workflow(self) -> None:
        candidate = _candidate_profile()
        job = _job_profile()
        skill_gap = _skill_gap()
        job_match = _job_match()
        expected = _interview_preparation()
        request_data = {
            "candidate_profile": candidate.model_dump(),
            "job_profile": job.model_dump(),
            "skill_gap": skill_gap.model_dump(),
            "job_match": job_match.model_dump(),
        }

        with patch(
            "app.api.routes.interview.run_interview_preparation",
            return_value=expected,
        ) as prepare:
            response = self.client.post(
                "/api/v1/interview/prepare",
                json=request_data,
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), expected)
        self.assertEqual(
            set(response.json()),
            {
                "role",
                "technical_questions",
                "hr_questions",
                "project_questions",
                "skill_gap_questions",
                "preparation_topics",
                "recommended_focus_areas",
                "retrieved_topics",
            },
        )
        prepare.assert_called_once_with(
            candidate_profile=candidate,
            job_profile=job,
            skill_gap=skill_gap,
            job_match=job_match,
        )

    def test_missing_request_body_returns_validation_error(self) -> None:
        response = self.client.post("/api/v1/interview/prepare")

        self.assertEqual(response.status_code, 422)

    def test_blank_required_profile_string_returns_validation_error(self) -> None:
        candidate = _candidate_profile().model_dump()
        candidate["candidate_name"] = "  "

        response = self.client.post(
            "/api/v1/interview/prepare",
            json={"candidate_profile": candidate},
        )

        self.assertEqual(response.status_code, 422)

    def test_invalid_nested_profile_structure_returns_validation_error(self) -> None:
        response = self.client.post(
            "/api/v1/interview/prepare",
            json={"candidate_profile": {"candidate_name": "Synthetic Candidate"}},
        )

        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
