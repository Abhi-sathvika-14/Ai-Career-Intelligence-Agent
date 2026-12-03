"""Tests for the resume-analysis REST endpoint."""

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.agents.resume_analyzer_agent import ResumeAnalysis
from app.api.main import app

RESUME_TEXT = (
    "Python developer with Java experience, MySQL knowledge, HTML, CSS, "
    "JavaScript, and experience building software projects."
)


def _resume_analysis() -> ResumeAnalysis:
    """Return a synthetic structured profile for an offline API test."""
    return ResumeAnalysis(
        candidate_name="Not specified",
        education=[],
        technical_skills=["Software development"],
        programming_languages=["Python", "Java", "JavaScript"],
        frameworks_and_libraries=[],
        databases=["MySQL"],
        tools_and_technologies=["HTML", "CSS"],
        projects=["Software projects"],
        certifications=[],
        experience=["Software project development"],
        soft_skills=[],
        missing_information=["Education", "Work history"],
        important_keywords=["Python", "Java", "MySQL"],
    )


class ResumeAPITest(unittest.TestCase):
    """Exercise request validation and workflow delegation."""

    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_valid_resume_returns_structured_analysis_and_uses_workflow(self) -> None:
        expected = _resume_analysis()

        with patch(
            "app.api.routes.resume.run_resume_analysis",
            return_value=expected,
        ) as analyze:
            response = self.client.post(
                "/api/v1/resume/analyze",
                json={"resume_text": RESUME_TEXT},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), expected.model_dump())
        self.assertEqual(
            set(response.json()),
            set(ResumeAnalysis.model_fields),
        )
        analyze.assert_called_once_with(RESUME_TEXT)

    def test_empty_resume_returns_validation_error(self) -> None:
        response = self.client.post(
            "/api/v1/resume/analyze",
            json={"resume_text": ""},
        )

        self.assertEqual(response.status_code, 422)

    def test_whitespace_only_resume_returns_validation_error(self) -> None:
        response = self.client.post(
            "/api/v1/resume/analyze",
            json={"resume_text": "   \n\t"},
        )

        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
