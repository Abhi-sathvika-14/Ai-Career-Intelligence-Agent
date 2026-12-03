"""Offline test for the Resume Analyzer Agent."""

import sys
import unittest
from pathlib import Path

from langchain_core.runnables import RunnableLambda

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.agents.resume_analyzer_agent import ResumeAnalysis
from app.graph.resume_graph import analyze_resume


class FakeResumeModel:
    """Deterministic model used for offline resume testing."""

    def with_structured_output(self, schema):
        expected = ResumeAnalysis(
            candidate_name="Alex Morgan",
            education=[
                "BSc Computer Science, State University",
            ],
            technical_skills=[
                "Software development",
                "REST API design",
                "Problem solving",
            ],
            programming_languages=["Python", "JavaScript", "SQL"],
            frameworks_and_libraries=["FastAPI", "React", "Pandas"],
            databases=["PostgreSQL", "MongoDB"],
            tools_and_technologies=["Git", "Docker", "Linux"],
            projects=[
                "Built a job matching web application",
                "Created an automated data reporting dashboard",
            ],
            certifications=["AWS Certified Cloud Practitioner"],
            experience=[
                "Software Developer at Example Technologies",
                "Software Engineering Intern at Example Labs",
            ],
            soft_skills=["Communication", "Teamwork", "Time management"],
            missing_information=["Phone number", "Location"],
            important_keywords=[
                "Python",
                "FastAPI",
                "React",
                "PostgreSQL",
                "Docker",
            ],
        )
        return RunnableLambda(lambda _: expected)


class ResumeAnalyzerTest(unittest.TestCase):
    def test_generic_resume_analysis(self) -> None:
        resume_text = """
        Alex Morgan
        BSc Computer Science, State University

        Software Developer at Example Technologies
        Built REST APIs and web applications using Python, FastAPI,
        PostgreSQL, React, Docker, and Git.

        Software Engineering Intern at Example Labs
        Created reporting dashboards using Python, Pandas, SQL,
        JavaScript, and MongoDB.

        Certification: AWS Certified Cloud Practitioner

        Projects:
        - Job matching web application
        - Automated data reporting dashboard

        Skills include teamwork, communication, and time management.
        """

        result = analyze_resume(resume_text, model=FakeResumeModel())

        self.assertIsInstance(result, ResumeAnalysis)
        self.assertEqual(result.candidate_name, "Alex Morgan")
        self.assertIn("Python", result.programming_languages)
        self.assertIn("FastAPI", result.frameworks_and_libraries)
        self.assertIn("PostgreSQL", result.databases)
        self.assertTrue(result.projects)
        self.assertTrue(result.certifications)
        self.assertTrue(result.experience)
        self.assertTrue(result.soft_skills)
        self.assertTrue(result.important_keywords)
        self.assertEqual(
            set(result.model_dump()),
            {
                "candidate_name",
                "education",
                "technical_skills",
                "programming_languages",
                "frameworks_and_libraries",
                "databases",
                "tools_and_technologies",
                "projects",
                "certifications",
                "experience",
                "soft_skills",
                "missing_information",
                "important_keywords",
            },
        )

    def test_realistic_generic_software_developer_resume(self) -> None:
        resume_text = """
        Jordan Lee
        Software Engineer
        MEng Computer Engineering, Metro Technical University

        EXPERIENCE
        Backend Engineer, Northstar Systems | 2022-Present
        - Built Python and FastAPI services for customer data processing.
        - Designed PostgreSQL schemas and optimized SQL queries.
        - Added Dockerized deployments and GitHub Actions CI pipelines.
        - Collaborated with product and QA teams in agile delivery.

        Junior Developer, Harbor Apps | 2020-2022
        - Developed REST APIs using Java and Spring Boot.
        - Worked with Redis and MongoDB.
        - Wrote automated unit and integration tests.

        PROJECTS
        Inventory Platform: React, FastAPI, PostgreSQL, Docker
        ETL Pipeline: Python, Pandas, Apache Airflow

        CERTIFICATIONS
        No certifications listed.

        SKILLS
        Python, Java, SQL, FastAPI, Spring Boot, React, PostgreSQL,
        MongoDB, Redis, Docker, Git, Linux
        """

        realistic_result = ResumeAnalysis(
            candidate_name="Jordan Lee",
            education=["MEng Computer Engineering, Metro Technical University"],
            technical_skills=["Backend development", "REST API development", "CI/CD"],
            programming_languages=["Python", "Java", "SQL"],
            frameworks_and_libraries=["FastAPI", "Spring Boot", "React", "Pandas"],
            databases=["PostgreSQL", "MongoDB", "Redis"],
            tools_and_technologies=[
                "Docker",
                "Git",
                "GitHub Actions",
                "Linux",
                "Apache Airflow",
            ],
            projects=[
                "Inventory Platform using React, FastAPI, PostgreSQL, and Docker",
                "ETL Pipeline using Python, Pandas, and Apache Airflow",
            ],
            certifications=[],
            experience=[
                "Backend Engineer at Northstar Systems (2022-Present)",
                "Junior Developer at Harbor Apps (2020-2022)",
            ],
            soft_skills=["Collaboration", "Agile delivery"],
            missing_information=["Certifications section has no certifications listed"],
            important_keywords=[
                "Python",
                "FastAPI",
                "PostgreSQL",
                "Docker",
                "Java",
                "Spring Boot",
                "MongoDB",
                "Redis",
            ],
        )

        model = FakeResumeModel()
        model.expected = realistic_result
        model.with_structured_output = lambda schema: RunnableLambda(
            lambda _: realistic_result
        )

        result = analyze_resume(resume_text, model=model)

        self.assertIsInstance(result, ResumeAnalysis)
        self.assertEqual(result.candidate_name, "Jordan Lee")
        self.assertIn("Python", result.programming_languages)
        self.assertIn("FastAPI", result.frameworks_and_libraries)
        self.assertIn("PostgreSQL", result.databases)
        self.assertIn("Docker", result.tools_and_technologies)
        self.assertTrue(result.projects)
        self.assertEqual(result.certifications, [])
        self.assertTrue(result.experience)
        self.assertTrue(result.missing_information)

    def test_empty_resume_text_is_rejected_safely(self) -> None:
        with self.assertRaisesRegex(ValueError, "resume_text cannot be empty"):
            analyze_resume("   ", model=FakeResumeModel())


if __name__ == "__main__":
    unittest.main()
