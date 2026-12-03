"""Optional live OpenAI integration test for the Career Analysis Agent."""

import os
import sys
import unittest
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

from app.agents.career_agent import CareerAnalysis
from app.graph.career_graph import analyze_job_description


@unittest.skipUnless(
    bool(os.getenv("OPENAI_API_KEY"))
    and os.getenv("ALLOW_OPENAI_INTEGRATION_TEST") == "1",
    "Live OpenAI integration test is disabled for offline test runs",
)
class CareerAgentOpenAIIntegrationTest(unittest.TestCase):
    def test_live_python_developer_job_description(self) -> None:
        job_description = """
        Python Developer

        We need a Python Developer with 3+ years of experience to develop
        backend applications and REST APIs using SQL databases.
        Docker and FastAPI are preferred.
        A Bachelor's degree in Computer Science is required.
        """

        result = analyze_job_description(job_description)

        self.assertIsInstance(result, CareerAnalysis)
        self.assertTrue(result.job_title)
        self.assertIsInstance(result.required_skills, list)
        self.assertIsInstance(result.preferred_skills, list)
        self.assertTrue(result.experience_required)
        self.assertIsInstance(result.responsibilities, list)
        self.assertIsInstance(result.education_requirements, list)
        self.assertIsInstance(result.important_keywords, list)


if __name__ == "__main__":
    unittest.main()
