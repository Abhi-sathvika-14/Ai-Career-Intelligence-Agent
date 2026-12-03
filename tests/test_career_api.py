"""Tests for the career-analysis REST endpoint."""

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.agents.career_agent import CareerAnalysis
from app.api.main import app

JOB_DESCRIPTION = (
    "Python Developer. Build web services with Django and PostgreSQL. "
    "Design APIs, write tests, and collaborate with the engineering team."
)


def _career_analysis() -> CareerAnalysis:
    """Return a synthetic structured career profile for an offline test."""
    return CareerAnalysis(
        job_title="Python Developer",
        required_skills=["Python", "Django", "PostgreSQL"],
        preferred_skills=[],
        experience_required="Not specified",
        responsibilities=["Build web services", "Design APIs", "Write tests"],
        education_requirements=[],
        important_keywords=["Python", "Django", "PostgreSQL", "APIs"],
    )


class CareerAPITest(unittest.TestCase):
    """Exercise request validation and career-workflow delegation."""

    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_valid_request_returns_structured_analysis_and_uses_workflow(self) -> None:
        expected = _career_analysis()

        with patch(
            "app.api.routes.career.run_career_analysis",
            return_value=expected,
        ) as analyze:
            response = self.client.post(
                "/api/v1/career/analyze",
                json={"job_description": JOB_DESCRIPTION},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), expected.model_dump())
        self.assertEqual(
            set(response.json()),
            set(CareerAnalysis.model_fields),
        )
        analyze.assert_called_once_with(JOB_DESCRIPTION)

    def test_empty_job_description_returns_validation_error(self) -> None:
        response = self.client.post(
            "/api/v1/career/analyze",
            json={"job_description": ""},
        )

        self.assertEqual(response.status_code, 422)

    def test_whitespace_only_job_description_returns_validation_error(self) -> None:
        response = self.client.post(
            "/api/v1/career/analyze",
            json={"job_description": "   \n\t"},
        )

        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
