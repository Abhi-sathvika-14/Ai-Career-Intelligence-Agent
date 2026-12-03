"""Tests for the end-to-end Supervisor workflow API."""

import unittest
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.api.main import app

RESUME_TEXT = (
    "Synthetic candidate with Python, Django, PostgreSQL, and a backend API project."
)
JOB_DESCRIPTION = (
    "Example Systems seeks a Python Developer to build Django APIs with "
    "PostgreSQL and write automated tests."
)


def _workflow_result() -> dict[str, object]:
    """Return a synthetic end-to-end result matching Supervisor fields."""
    return {
        "candidate_profile": {"candidate_name": "Synthetic Candidate"},
        "job_profile": {"job_title": "Python Developer"},
        "career_analysis": {"job_title": "Python Developer"},
        "job_match": {"overall_match_score": 75},
        "skill_gap": {"overall_skill_gap_score": 25},
        "interview_preparation": {
            "role": "Python Developer",
            "technical_questions": [],
            "hr_questions": [],
            "project_questions": [],
            "skill_gap_questions": [],
            "preparation_topics": ["Python", "Django"],
            "recommended_focus_areas": ["Review Django APIs"],
            "retrieved_topics": ["Django"],
        },
        "routing_decision": "STRONG_MATCH",
        "workflow_reason": "Synthetic workflow completed successfully.",
        "workflow_status": "completed",
        "errors": [],
    }


class WorkflowAPITest(unittest.TestCase):
    """Exercise request validation and delegation to the Supervisor."""

    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_valid_request_returns_workflow_result_and_delegates(self) -> None:
        expected = _workflow_result()
        request_data = {
            "resume_text": RESUME_TEXT,
            "job_description": JOB_DESCRIPTION,
        }

        with patch(
            "app.api.routes.workflow.run_supervisor_workflow",
            return_value=expected,
        ) as run_workflow:
            response = self.client.post(
                "/api/v1/workflow/run",
                json=request_data,
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), expected)
        self.assertEqual(
            set(response.json()),
            {
                "candidate_profile",
                "job_profile",
                "career_analysis",
                "job_match",
                "skill_gap",
                "interview_preparation",
                "routing_decision",
                "workflow_reason",
                "workflow_status",
                "errors",
            },
        )
        run_workflow.assert_called_once_with(**request_data)

    def test_empty_resume_returns_validation_error(self) -> None:
        response = self.client.post(
            "/api/v1/workflow/run",
            json={
                "resume_text": "",
                "job_description": JOB_DESCRIPTION,
            },
        )

        self.assertEqual(response.status_code, 422)

    def test_empty_job_description_returns_validation_error(self) -> None:
        response = self.client.post(
            "/api/v1/workflow/run",
            json={
                "resume_text": RESUME_TEXT,
                "job_description": "",
            },
        )

        self.assertEqual(response.status_code, 422)

    def test_whitespace_only_required_input_returns_validation_error(self) -> None:
        response = self.client.post(
            "/api/v1/workflow/run",
            json={
                "resume_text": "   \n\t",
                "job_description": JOB_DESCRIPTION,
            },
        )

        self.assertEqual(response.status_code, 422)

    def test_whitespace_only_job_description_returns_validation_error(self) -> None:
        response = self.client.post(
            "/api/v1/workflow/run",
            json={
                "resume_text": RESUME_TEXT,
                "job_description": "   \n\t",
            },
        )

        self.assertEqual(response.status_code, 422)

    def test_missing_required_input_returns_validation_error(self) -> None:
        response = self.client.post(
            "/api/v1/workflow/run",
            json={"resume_text": RESUME_TEXT},
        )

        self.assertEqual(response.status_code, 422)

    def test_unexpected_workflow_exception_returns_safe_internal_error(self) -> None:
        client = TestClient(app, raise_server_exceptions=False)
        sensitive_error = "secret-token C:\\internal\\path traceback"

        with patch(
            "app.api.routes.workflow.run_supervisor_workflow",
            side_effect=RuntimeError(sensitive_error),
        ):
            response = client.post(
                "/api/v1/workflow/run",
                json={
                    "resume_text": RESUME_TEXT,
                    "job_description": JOB_DESCRIPTION,
                },
            )

        self.assertEqual(response.status_code, 500)
        self.assertEqual(
            response.json(),
            {"detail": "An unexpected error occurred."},
        )
        self.assertNotIn(sensitive_error, response.text)
        self.assertNotIn("Traceback", response.text)

    def test_http_exception_is_not_converted_to_internal_error(self) -> None:
        client = TestClient(app, raise_server_exceptions=False)

        with patch(
            "app.api.routes.workflow.run_supervisor_workflow",
            side_effect=HTTPException(status_code=418, detail="Workflow declined"),
        ):
            response = client.post(
                "/api/v1/workflow/run",
                json={
                    "resume_text": RESUME_TEXT,
                    "job_description": JOB_DESCRIPTION,
                },
            )

        self.assertEqual(response.status_code, 418)
        self.assertEqual(response.json(), {"detail": "Workflow declined"})


if __name__ == "__main__":
    unittest.main()
