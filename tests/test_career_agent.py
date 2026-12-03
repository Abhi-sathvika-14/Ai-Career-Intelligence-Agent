"""Test the career agent using a sample job description."""

import sys
import unittest
from pathlib import Path

from langchain_core.runnables import RunnableLambda

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.agents.career_agent import CareerAnalysis
from app.graph.career_graph import analyze_job_description


class FakeChatModel:
    """Deterministic model used for an offline test."""

    def with_structured_output(self, schema):
        expected = CareerAnalysis(
            job_title="Python Developer",
            required_skills=["Python", "REST APIs", "SQL"],
            preferred_skills=["Docker", "FastAPI"],
            experience_required="3+ years",
            responsibilities=[
                "Develop Python applications",
                "Build REST APIs",
                "Collaborate with engineering teams",
            ],
            education_requirements=["Bachelor's degree in Computer Science or related field"],
            important_keywords=["Python", "REST", "SQL", "Docker", "FastAPI"],
        )
        return RunnableLambda(lambda _: expected)


class CareerAgentTest(unittest.TestCase):
    def test_sample_python_developer_job_description(self) -> None:
        job_description = """
        Python Developer

        We are looking for a Python Developer with 3+ years of experience.
        The successful candidate will develop Python applications, build REST APIs,
        work with SQL databases, and collaborate with engineering teams.

        Required skills: Python, REST APIs, SQL.
        Preferred skills: Docker, FastAPI.
        A Bachelor's degree in Computer Science or a related field is required.
        """

        result = analyze_job_description(job_description, model=FakeChatModel())

        self.assertIsInstance(result, CareerAnalysis)
        self.assertEqual(result.job_title, "Python Developer")
        self.assertIn("Python", result.required_skills)
        self.assertIn("Docker", result.preferred_skills)
        self.assertIn("3+", result.experience_required)
        self.assertTrue(result.responsibilities)
        self.assertTrue(result.education_requirements)
        self.assertTrue(result.important_keywords)
        self.assertEqual(
            set(result.model_dump()),
            {
                "job_title",
                "required_skills",
                "preferred_skills",
                "experience_required",
                "responsibilities",
                "education_requirements",
                "important_keywords",
            },
        )


if __name__ == "__main__":
    unittest.main()
