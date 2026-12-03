"""Tests for the job research REST endpoint."""

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.agents.job_research_agent import JobResearch
from app.api.main import app

JOB_POSTING = (
    "Example Systems is hiring a Python Developer in Remote. "
    "Build Django services with PostgreSQL, write automated tests, "
    "and collaborate with product engineers."
)


def _job_research() -> JobResearch:
    """Return a synthetic structured job profile for an offline test."""
    return JobResearch(
        company_name="Example Systems",
        job_title="Python Developer",
        job_type="Full-time",
        location="Remote",
        experience_required="Not specified",
        education_requirements=[],
        required_skills=["Python", "Django", "PostgreSQL"],
        preferred_skills=[],
        responsibilities=["Build Django services", "Write automated tests"],
        technologies=["Python", "Django", "PostgreSQL"],
        important_keywords=["Python", "Django", "PostgreSQL"],
        salary_information="Not specified",
        application_information="Not specified",
        missing_information=["Salary information"],
    )


class JobResearchAPITest(unittest.TestCase):
    """Exercise request validation and job research workflow delegation."""

    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_valid_request_returns_structured_result_and_uses_workflow(self) -> None:
        expected = _job_research()

        with patch(
            "app.api.routes.job_research.run_job_research",
            return_value=expected,
        ) as research:
            response = self.client.post(
                "/api/v1/job/research",
                json={"job_posting": JOB_POSTING},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), expected.model_dump())
        self.assertEqual(
            set(response.json()),
            set(JobResearch.model_fields),
        )
        research.assert_called_once_with(JOB_POSTING)

    def test_empty_job_posting_returns_validation_error(self) -> None:
        response = self.client.post(
            "/api/v1/job/research",
            json={"job_posting": ""},
        )

        self.assertEqual(response.status_code, 422)

    def test_whitespace_only_job_posting_returns_validation_error(self) -> None:
        response = self.client.post(
            "/api/v1/job/research",
            json={"job_posting": "   \n\t"},
        )

        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
