"""Tests for the skill-gap REST endpoint."""

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.agents.skill_gap_agent import SkillGapResult, SkillPriority
from app.api.main import app


def _skill_gap_result() -> SkillGapResult:
    """Return a synthetic structured skill-gap result."""
    return SkillGapResult(
        overall_skill_gap_score=40,
        matched_skills=["Python", "Django"],
        missing_required_skills=["SQL"],
        missing_preferred_skills=["Docker"],
        missing_technologies=["PostgreSQL"],
        skill_priorities=[
            SkillPriority(skill="SQL", priority="High"),
            SkillPriority(skill="Docker", priority="Medium"),
            SkillPriority(skill="PostgreSQL", priority="Low"),
        ],
        learning_recommendations=["Practice SQL in a small project."],
        strengths=["Has required skills: Python"],
        summary="The candidate has a moderate skill gap.",
    )


class SkillGapAPITest(unittest.TestCase):
    """Exercise request validation and workflow delegation."""

    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_valid_request_returns_structured_result_and_uses_workflow(self) -> None:
        request_data = {
            "candidate_skills": ["Python", "Django"],
            "job_required_skills": ["Python", "SQL"],
            "job_preferred_skills": ["Docker"],
            "job_technologies": ["Django", "PostgreSQL"],
        }
        expected = _skill_gap_result()

        with patch(
            "app.api.routes.skill_gap.run_skill_gap_analysis",
            return_value=expected,
        ) as analyze:
            response = self.client.post(
                "/api/v1/skill-gap",
                json=request_data,
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), expected.model_dump())
        self.assertEqual(
            set(response.json()),
            set(SkillGapResult.model_fields),
        )
        analyze.assert_called_once_with(**request_data)

    def test_missing_request_body_returns_validation_error(self) -> None:
        response = self.client.post("/api/v1/skill-gap")

        self.assertEqual(response.status_code, 422)

    def test_empty_or_whitespace_skill_entries_are_rejected(self) -> None:
        for invalid_skill in ("", "   \n\t"):
            with self.subTest(invalid_skill=repr(invalid_skill)):
                response = self.client.post(
                    "/api/v1/skill-gap",
                    json={"candidate_skills": [invalid_skill]},
                )
                self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
