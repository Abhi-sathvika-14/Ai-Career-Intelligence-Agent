"""Offline tests for the deterministic Skill Gap Agent."""

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.agents.skill_gap_agent import SkillGapResult
from app.graph.skill_gap_graph import analyze_skill_gap


class SkillGapAgentTest(unittest.TestCase):
    def test_strong_skill_match_has_small_gap(self) -> None:
        result = analyze_skill_gap(
            candidate_skills=[
                "Python",
                "SQL",
                "REST APIs",
                "Docker",
                "FastAPI",
                "PostgreSQL",
                "AWS",
            ],
            job_required_skills=["Python", "SQL", "REST APIs"],
            job_preferred_skills=["Docker", "FastAPI"],
            job_technologies=["Python", "PostgreSQL", "AWS"],
        )

        self.assertIsInstance(result, SkillGapResult)
        self.assertLessEqual(result.overall_skill_gap_score, 30)
        self.assertIn("Python", result.matched_skills)
        self.assertEqual(result.missing_required_skills, [])
        self.assertEqual(result.missing_preferred_skills, [])
        self.assertEqual(result.missing_technologies, [])

    def test_partial_match_has_required_preferred_and_technology_gaps(self) -> None:
        result = analyze_skill_gap(
            candidate_skills=["Python", "JavaScript", "React", "Git"],
            job_required_skills=["Python", "SQL", "REST APIs"],
            job_preferred_skills=["Docker", "FastAPI"],
            job_technologies=["PostgreSQL", "Docker", "AWS"],
        )

        self.assertGreater(result.overall_skill_gap_score, 30)
        self.assertIn("SQL", result.missing_required_skills)
        self.assertIn("REST APIs", result.missing_required_skills)
        self.assertIn("Docker", result.missing_preferred_skills)
        self.assertIn("PostgreSQL", result.missing_technologies)
        priorities = {item.skill: item.priority for item in result.skill_priorities}
        self.assertEqual(priorities["SQL"], "High")
        self.assertEqual(priorities["Docker"], "Medium")
        self.assertEqual(priorities["PostgreSQL"], "Low")
        self.assertTrue(result.learning_recommendations)

    def test_empty_information_has_no_fabricated_gap(self) -> None:
        result = analyze_skill_gap(
            candidate_skills=[],
            job_required_skills=[],
            job_preferred_skills=[],
            job_technologies=[],
        )

        self.assertIsInstance(result, SkillGapResult)
        self.assertEqual(result.overall_skill_gap_score, 0)
        self.assertEqual(result.matched_skills, [])
        self.assertEqual(result.missing_required_skills, [])
        self.assertEqual(result.missing_preferred_skills, [])
        self.assertEqual(result.missing_technologies, [])
        self.assertEqual(result.skill_priorities, [])
        self.assertTrue(result.summary)


if __name__ == "__main__":
    unittest.main()
