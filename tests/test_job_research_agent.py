"""Offline tests for the Job Research Agent."""

import sys
import unittest
from pathlib import Path

from langchain_core.runnables import RunnableLambda

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.agents.job_research_agent import JobResearch
from app.graph.job_research_graph import research_job


class FakeJobResearchModel:
    """Deterministic model used for offline job-posting tests."""

    def __init__(self, result: JobResearch) -> None:
        self.result = result

    def with_structured_output(self, schema):
        return RunnableLambda(lambda _: self.result)


class JobResearchAgentTest(unittest.TestCase):
    def test_normal_software_developer_job_description(self) -> None:
        job_posting = """
        Northwind Labs - Senior Software Developer

        Full-time, hybrid in Seattle, WA.
        We need a developer with 5+ years of experience in Python and
        distributed services. A Bachelor's degree in Computer Science is preferred.

        Responsibilities:
        - Build REST APIs and backend services
        - Review code and mentor engineers
        - Improve reliability and observability

        Required: Python, SQL, REST APIs, Git
        Preferred: Docker, Kubernetes, FastAPI

        Technologies: AWS, PostgreSQL, Redis, Docker, Kubernetes
        Salary: $130,000-$160,000 USD
        Apply by submitting a resume through our careers page.
        """

        expected = JobResearch(
            company_name="Northwind Labs",
            job_title="Senior Software Developer",
            job_type="Full-time",
            location="Hybrid - Seattle, WA",
            experience_required="5+ years",
            education_requirements=["Bachelor's degree in Computer Science preferred"],
            required_skills=["Python", "SQL", "REST APIs", "Git"],
            preferred_skills=["Docker", "Kubernetes", "FastAPI"],
            responsibilities=[
                "Build REST APIs and backend services",
                "Review code and mentor engineers",
                "Improve reliability and observability",
            ],
            technologies=["AWS", "PostgreSQL", "Redis", "Docker", "Kubernetes"],
            important_keywords=[
                "Python",
                "REST APIs",
                "AWS",
                "PostgreSQL",
                "Docker",
                "Kubernetes",
            ],
            salary_information="$130,000-$160,000 USD",
            application_information="Submit a resume through the careers page",
            missing_information=[],
        )

        result = research_job(job_posting, model=FakeJobResearchModel(expected))

        self.assertIsInstance(result, JobResearch)
        self.assertEqual(result.company_name, "Northwind Labs")
        self.assertEqual(result.job_title, "Senior Software Developer")
        self.assertIn("Python", result.required_skills)
        self.assertIn("Docker", result.preferred_skills)
        self.assertIn("AWS", result.technologies)
        self.assertEqual(result.salary_information, "$130,000-$160,000 USD")
        self.assertTrue(result.application_information)
        self.assertEqual(
            set(result.model_dump()),
            {
                "company_name",
                "job_title",
                "job_type",
                "location",
                "experience_required",
                "education_requirements",
                "required_skills",
                "preferred_skills",
                "responsibilities",
                "technologies",
                "important_keywords",
                "salary_information",
                "application_information",
                "missing_information",
            },
        )

    def test_incomplete_job_description_marks_missing_information(self) -> None:
        job_posting = "Software Developer needed. Python and SQL experience is required."
        expected = JobResearch(
            company_name="Not specified",
            job_title="Software Developer",
            job_type="Not specified",
            location="Not specified",
            experience_required="Not specified",
            education_requirements=[],
            required_skills=["Python", "SQL"],
            preferred_skills=[],
            responsibilities=[],
            technologies=[],
            important_keywords=["Python", "SQL", "Software Developer"],
            salary_information="Not specified",
            application_information="Not specified",
            missing_information=[
                "Company name",
                "Job type",
                "Location",
                "Experience requirement",
                "Education requirements",
                "Responsibilities",
                "Salary information",
                "Application information",
            ],
        )

        result = research_job(job_posting, model=FakeJobResearchModel(expected))

        self.assertIsInstance(result, JobResearch)
        self.assertEqual(result.company_name, "Not specified")
        self.assertIn("Python", result.required_skills)
        self.assertTrue(result.missing_information)

    def test_empty_job_posting_is_rejected_safely(self) -> None:
        model = FakeJobResearchModel(
            JobResearch(
                company_name="Not specified",
                job_title="Not specified",
                job_type="Not specified",
                location="Not specified",
                experience_required="Not specified",
                education_requirements=[],
                required_skills=[],
                preferred_skills=[],
                responsibilities=[],
                technologies=[],
                important_keywords=[],
                salary_information="Not specified",
                application_information="Not specified",
                missing_information=["Job posting is empty"],
            )
        )

        with self.assertRaisesRegex(ValueError, "job_posting must not be empty"):
            research_job("   ", model=model)


if __name__ == "__main__":
    unittest.main()
