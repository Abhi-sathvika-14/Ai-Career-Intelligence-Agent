"""Offline tests for deterministic job matching."""

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.agents.job_matching_agent import JobMatchResult
from app.agents.job_research_agent import JobResearch
from app.agents.resume_analyzer_agent import ResumeAnalysis
from app.graph.job_matching_graph import match_resume_to_job


class JobMatchingAgentTest(unittest.TestCase):
    def test_strong_candidate_job_match(self) -> None:
        resume = ResumeAnalysis(
            candidate_name="Taylor Smith",
            education=["BSc Computer Science"],
            technical_skills=["Backend development", "REST APIs"],
            programming_languages=["Python", "SQL"],
            frameworks_and_libraries=["FastAPI", "SQLAlchemy"],
            databases=["PostgreSQL", "Redis"],
            tools_and_technologies=["Git", "Docker", "AWS"],
            projects=["API platform", "Data pipeline"],
            certifications=[],
            experience=["Backend Engineer with 5 years of experience"],
            soft_skills=["Communication"],
            missing_information=[],
            important_keywords=["Python", "FastAPI", "PostgreSQL", "AWS"],
        )
        job = JobResearch(
            company_name="Example Software",
            job_title="Python Backend Developer",
            job_type="Full-time",
            location="Remote",
            experience_required="5 years",
            education_requirements=["Bachelor's degree in Computer Science"],
            required_skills=["Python", "SQL", "REST APIs"],
            preferred_skills=["Docker", "FastAPI"],
            responsibilities=["Build backend services"],
            technologies=["Python", "PostgreSQL", "AWS", "Docker"],
            important_keywords=["Python", "PostgreSQL", "AWS", "Docker"],
            salary_information="Not specified",
            application_information="Submit a resume",
            missing_information=[],
        )

        result = match_resume_to_job(resume, job)

        self.assertIsInstance(result, JobMatchResult)
        self.assertGreaterEqual(result.overall_match_score, 80)
        self.assertIn("Python", result.matching_skills)
        self.assertIn("PostgreSQL", result.matching_technologies)
        self.assertEqual(result.missing_skills, [])

    def test_partial_match_with_missing_skills(self) -> None:
        resume = ResumeAnalysis(
            candidate_name="Jordan Lee",
            education=["BSc Information Technology"],
            technical_skills=["Web development"],
            programming_languages=["JavaScript", "SQL"],
            frameworks_and_libraries=["React"],
            databases=["MongoDB"],
            tools_and_technologies=["Git"],
            projects=["Customer dashboard"],
            certifications=[],
            experience=["Software Developer with 2 years of experience"],
            soft_skills=["Teamwork"],
            missing_information=[],
            important_keywords=["JavaScript", "React", "MongoDB"],
        )
        job = JobResearch(
            company_name="Generic Systems",
            job_title="Python Developer",
            job_type="Full-time",
            location="Hybrid",
            experience_required="5 years",
            education_requirements=["Bachelor's degree in Computer Science"],
            required_skills=["Python", "SQL", "REST APIs"],
            preferred_skills=["Docker", "FastAPI"],
            responsibilities=["Develop APIs"],
            technologies=["Python", "PostgreSQL", "Docker", "AWS"],
            important_keywords=["Python", "PostgreSQL", "Docker"],
            salary_information="Not specified",
            application_information="Not specified",
            missing_information=["Salary", "Application process"],
        )

        result = match_resume_to_job(resume, job)

        self.assertGreater(result.overall_match_score, 0)
        self.assertLess(result.overall_match_score, 80)
        self.assertIn("Python", result.missing_skills)
        self.assertIn("PostgreSQL", result.missing_technologies)
        self.assertTrue(result.recommendations)

    def test_missing_empty_information_is_handled_safely(self) -> None:
        resume = ResumeAnalysis(
            candidate_name="Unknown",
            education=[],
            technical_skills=[],
            programming_languages=[],
            frameworks_and_libraries=[],
            databases=[],
            tools_and_technologies=[],
            projects=[],
            certifications=[],
            experience=[],
            soft_skills=[],
            missing_information=["All resume information is missing"],
            important_keywords=[],
        )
        job = JobResearch(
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
            missing_information=["All posting information is missing"],
        )

        result = match_resume_to_job(resume, job)

        self.assertIsInstance(result, JobMatchResult)
        self.assertEqual(result.overall_match_score, 0)
        self.assertEqual(result.matching_skills, [])
        self.assertEqual(result.missing_skills, [])
        self.assertEqual(result.matching_technologies, [])
        self.assertEqual(result.missing_technologies, [])
        self.assertIn("Experience requirement not specified", result.experience_match)
        self.assertTrue(result.recommendations)


if __name__ == "__main__":
    unittest.main()
