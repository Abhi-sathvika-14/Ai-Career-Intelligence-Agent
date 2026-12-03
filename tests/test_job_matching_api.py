"""Tests for the job matching REST endpoint."""

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.agents.job_matching_agent import JobMatchResult
from app.agents.job_research_agent import JobResearch
from app.agents.resume_analyzer_agent import ResumeAnalysis
from app.api.main import app


def _resume_profile() -> ResumeAnalysis:
    """Return a synthetic candidate profile for an offline API test."""
    return ResumeAnalysis(
        candidate_name="Sample Candidate",
        education=["BSc Computer Science"],
        technical_skills=["Backend development"],
        programming_languages=["Python"],
        frameworks_and_libraries=["Django"],
        databases=["PostgreSQL"],
        tools_and_technologies=["Git"],
        projects=["Inventory service"],
        certifications=[],
        experience=["Backend Developer"],
        soft_skills=["Communication"],
        missing_information=[],
        important_keywords=["Python", "Django"],
    )


def _job_profile() -> JobResearch:
    """Return a synthetic job profile for an offline API test."""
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


def _match_result() -> JobMatchResult:
    """Return a synthetic structured matching result."""
    return JobMatchResult(
        overall_match_score=70,
        matching_skills=["Python"],
        missing_skills=["SQL"],
        matching_technologies=["Django", "PostgreSQL"],
        missing_technologies=[],
        experience_match="Candidate experience could not be verified",
        education_match="Candidate education appears to align",
        matching_keywords=["Python", "Django"],
        strengths=["Matches required skills: Python"],
        weaknesses=["Missing required skills: SQL"],
        recommendations=["Build practical evidence for: SQL"],
    )


class JobMatchingAPITest(unittest.TestCase):
    """Exercise request validation and job matching workflow delegation."""

    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_valid_request_returns_structured_result_and_uses_workflow(self) -> None:
        resume = _resume_profile()
        job = _job_profile()
        expected = _match_result()

        with patch(
            "app.api.routes.job_matching.run_job_matching",
            return_value=expected,
        ) as match:
            response = self.client.post(
                "/api/v1/job/match",
                json={
                    "resume": resume.model_dump(),
                    "job": job.model_dump(),
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), expected.model_dump())
        self.assertEqual(
            set(response.json()),
            set(JobMatchResult.model_fields),
        )
        match.assert_called_once_with(resume=resume, job=job)

    def test_missing_candidate_or_job_profile_returns_validation_error(self) -> None:
        response = self.client.post(
            "/api/v1/job/match",
            json={"resume": _resume_profile().model_dump()},
        )

        self.assertEqual(response.status_code, 422)

    def test_empty_or_whitespace_required_profile_strings_are_rejected(self) -> None:
        resume_payload = _resume_profile().model_dump()
        job_payload = _job_profile().model_dump()

        for invalid_value in ("", "   \n\t"):
            with self.subTest(invalid_value=repr(invalid_value)):
                resume_payload["candidate_name"] = invalid_value
                response = self.client.post(
                    "/api/v1/job/match",
                    json={"resume": resume_payload, "job": job_payload},
                )
                self.assertEqual(response.status_code, 422)

    def test_blank_required_skill_entry_returns_validation_error(self) -> None:
        job_payload = _job_profile().model_dump()
        job_payload["required_skills"] = ["   "]

        response = self.client.post(
            "/api/v1/job/match",
            json={
                "resume": _resume_profile().model_dump(),
                "job": job_payload,
            },
        )

        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
