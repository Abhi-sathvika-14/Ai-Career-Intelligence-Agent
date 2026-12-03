"""Tests for the FastAPI application foundation."""

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.api.main import app


class APIApplicationTest(unittest.TestCase):
    """Verify the basic API routes and generated OpenAPI schema."""

    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_root_identifies_the_application(self) -> None:
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {"application": "AI Career Intelligence & Job Matching Agent"},
        )

    def test_health_returns_service_status(self) -> None:
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")
        self.assertEqual(response.json()["service"], "ai-career-agent")

    def test_openapi_documentation_is_available(self) -> None:
        response = self.client.get("/openapi.json")

        self.assertEqual(response.status_code, 200)
        schema = response.json()
        self.assertEqual(
            schema["info"]["title"],
            "AI Career Intelligence & Job Matching Agent",
        )
        self.assertEqual(
            set(schema["paths"]),
            {
                "/",
                "/health",
                "/api/v1/career/analyze",
                "/api/v1/interview/prepare",
                "/api/v1/job/match",
                "/api/v1/job/research",
                "/api/v1/resume/analyze",
                "/api/v1/skill-gap",
                "/api/v1/workflow/run",
            },
        )

    def test_local_frontend_can_preflight_workflow_request(self) -> None:
        response = self.client.options(
            "/api/v1/workflow/run",
            headers={
                "Origin": "http://127.0.0.1:5500",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.headers["access-control-allow-origin"],
            "http://127.0.0.1:5500",
        )

    def test_local_frontend_receives_cors_headers_on_workflow_server_error(self) -> None:
        client = TestClient(app, raise_server_exceptions=False)
        with patch(
            "app.api.routes.workflow.run_supervisor_workflow",
            side_effect=RuntimeError("synthetic internal details"),
        ):
            response = client.post(
                "/api/v1/workflow/run",
                json={
                    "resume_text": "Synthetic resume",
                    "job_description": "Synthetic job description",
                },
                headers={"Origin": "http://127.0.0.1:5500"},
            )

        self.assertEqual(response.status_code, 500)
        self.assertEqual(
            response.headers["access-control-allow-origin"],
            "http://127.0.0.1:5500",
        )


if __name__ == "__main__":
    unittest.main()
