"""Offline tests for Supervisor graph orchestration."""

import sys
import unittest
from pathlib import Path

from langchain_core.runnables import RunnableLambda

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.agents.career_agent import CareerAnalysis
from app.agents.job_research_agent import JobResearch
from app.agents.interview_agent import InterviewPreparation
from app.agents.resume_analyzer_agent import ResumeAnalysis
from app.graph.supervisor_graph import (
    CareerWorkflowResult,
    run_career_workflow,
)


class FakeStructuredModel:
    """Deterministic model that returns one Pydantic object."""

    def __init__(self, result) -> None:
        self.result = result

    def with_structured_output(self, schema):
        return RunnableLambda(lambda _: self.result)


class SupervisorGraphTest(unittest.TestCase):
    def setUp(self) -> None:
        self.resume = ResumeAnalysis(
            candidate_name="Jordan Lee",
            education=["BSc Computer Science"],
            technical_skills=["Backend development", "REST APIs"],
            programming_languages=["Python", "SQL"],
            frameworks_and_libraries=["FastAPI"],
            databases=["PostgreSQL"],
            tools_and_technologies=["Git", "Docker"],
            projects=["Generic API platform"],
            certifications=[],
            experience=["Backend Developer with 4 years of experience"],
            soft_skills=["Communication", "Teamwork"],
            missing_information=[],
            important_keywords=["Python", "FastAPI", "PostgreSQL", "Docker"],
        )
        self.career = CareerAnalysis(
            job_title="Python Developer",
            required_skills=["Python", "SQL", "REST APIs"],
            preferred_skills=["Docker", "FastAPI"],
            experience_required="3+ years",
            responsibilities=["Build APIs", "Improve backend services"],
            education_requirements=["Bachelor's degree in Computer Science"],
            important_keywords=["Python", "SQL", "FastAPI", "Docker"],
        )
        self.job_research = JobResearch(
            company_name="Example Software",
            job_title="Python Developer",
            job_type="Full-time",
            location="Remote",
            experience_required="3 years",
            education_requirements=["Bachelor's degree in Computer Science"],
            required_skills=["Python", "SQL", "REST APIs", "Kubernetes"],
            preferred_skills=["Docker", "FastAPI", "Redis"],
            responsibilities=["Build APIs", "Improve backend services"],
            technologies=["Python", "PostgreSQL", "Docker", "Kubernetes"],
            important_keywords=["Python", "SQL", "FastAPI", "Docker"],
            salary_information="$110,000-$140,000",
            application_information="Submit a resume",
            missing_information=[],
        )

    def run_mock_workflow(self, resume_text: str, job_description: str):
        return run_career_workflow(
            resume_text=resume_text,
            job_description=job_description,
            resume_model=FakeStructuredModel(self.resume),
            career_model=FakeStructuredModel(self.career),
            job_research_model=FakeStructuredModel(self.job_research),
        )

    def test_complete_resume_and_job_description(self) -> None:
        result = self.run_mock_workflow(
            "Generic resume text for a software developer.",
            "Generic Python Developer job description.",
        )

        self.assertIsInstance(result, CareerWorkflowResult)
        self.assertEqual(result.workflow_status, "completed")
        self.assertEqual(result.errors, [])
        self.assertIsInstance(result.candidate_profile, ResumeAnalysis)
        self.assertIsInstance(result.career_analysis, CareerAnalysis)
        self.assertIsInstance(result.job_profile, JobResearch)
        self.assertIsNotNone(result.job_match)
        self.assertIsNotNone(result.skill_gap)
        self.assertIsNotNone(result.interview_preparation)
        self.assertIn(
            result.routing_decision,
            ("STRONG_MATCH", "NEEDS_IMPROVEMENT"),
        )
        self.assertTrue(result.workflow_reason)

    def test_missing_resume_input_stops_safely(self) -> None:
        result = self.run_mock_workflow(
            "",
            "Generic Python Developer job description.",
        )

        self.assertEqual(result.workflow_status, "failed")
        self.assertIn("Resume text is missing", result.errors)
        self.assertIsNone(result.candidate_profile)
        self.assertIsNone(result.job_profile)
        self.assertIsNone(result.job_match)
        self.assertIsNone(result.skill_gap)
        self.assertIsNone(result.interview_preparation)
        self.assertIsNone(result.routing_decision)
        self.assertIsNone(result.workflow_reason)

    def test_missing_job_description_stops_safely(self) -> None:
        result = self.run_mock_workflow(
            "Generic resume text for a software developer.",
            "",
        )

        self.assertEqual(result.workflow_status, "failed")
        self.assertIn("Job description is missing", result.errors)
        self.assertIsNone(result.career_analysis)
        self.assertIsNone(result.job_profile)
        self.assertIsNone(result.job_match)
        self.assertIsNone(result.skill_gap)
        self.assertIsNone(result.interview_preparation)
        self.assertIsNone(result.routing_decision)
        self.assertIsNone(result.workflow_reason)

    def test_successful_end_to_end_state_flow(self) -> None:
        result = self.run_mock_workflow(
            "Generic software developer resume.",
            "Generic full-time software developer posting.",
        )

        self.assertEqual(result.workflow_status, "completed")
        self.assertIn("Python", result.candidate_profile.programming_languages)
        self.assertEqual(result.job_profile.job_title, "Python Developer")
        self.assertEqual(result.career_analysis.job_title, "Python Developer")
        self.assertIn("Python", result.job_match.matching_skills)
        self.assertIn("Kubernetes", result.job_match.missing_skills)
        self.assertGreaterEqual(result.job_match.overall_match_score, 0)
        self.assertLessEqual(result.job_match.overall_match_score, 100)
        self.assertGreaterEqual(result.skill_gap.overall_skill_gap_score, 0)
        self.assertLessEqual(result.skill_gap.overall_skill_gap_score, 100)
        self.assertIsInstance(
            result.interview_preparation, InterviewPreparation
        )
        self.assertEqual(
            result.interview_preparation.role,
            "Python Developer",
        )
        self.assertIn("Python", result.interview_preparation.retrieved_topics)
        self.assertIn("SQL", result.interview_preparation.retrieved_topics)
        technical_text = " ".join(
            question.question
            for question in result.interview_preparation.technical_questions
        )
        self.assertIn("Python", technical_text)
        project_text = " ".join(
            question.question
            for question in result.interview_preparation.project_questions
        )
        self.assertIn("Generic API platform", project_text)
        skill_gap_text = " ".join(
            question.question
            for question in result.interview_preparation.skill_gap_questions
        )
        self.assertIn("Kubernetes", skill_gap_text)
        self.assertIn("Redis", skill_gap_text)

    def test_strong_match_routing(self) -> None:
        strong_resume = ResumeAnalysis(
            candidate_name="Synthetic Strong Candidate",
            education=["BSc Computer Science"],
            technical_skills=["Backend development", "REST APIs"],
            programming_languages=["Python", "SQL"],
            frameworks_and_libraries=["FastAPI"],
            databases=["PostgreSQL"],
            tools_and_technologies=["Git", "Docker"],
            projects=["Synthetic API project"],
            certifications=[],
            experience=["Python Developer with 5 years of experience"],
            soft_skills=["Communication"],
            missing_information=[],
            important_keywords=["Python", "SQL", "REST APIs", "FastAPI"],
        )
        strong_job = JobResearch(
            company_name="Synthetic Company",
            job_title="Python Developer",
            job_type="Full-time",
            location="Remote",
            experience_required="3 years",
            education_requirements=["Bachelor's degree in Computer Science"],
            required_skills=["Python", "SQL", "REST APIs"],
            preferred_skills=["Docker", "FastAPI"],
            responsibilities=["Build APIs"],
            technologies=["Python", "PostgreSQL"],
            important_keywords=["Python", "SQL", "REST APIs"],
            salary_information="Not specified",
            application_information="Apply online",
            missing_information=[],
        )

        result = run_career_workflow(
            resume_text="Synthetic strong resume",
            job_description="Synthetic strong job",
            resume_model=FakeStructuredModel(strong_resume),
            career_model=FakeStructuredModel(
                CareerAnalysis(
                    job_title="Python Developer",
                    required_skills=["Python", "SQL", "REST APIs"],
                    preferred_skills=["Docker", "FastAPI"],
                    experience_required="3 years",
                    responsibilities=["Build APIs"],
                    education_requirements=["Bachelor's degree"],
                    important_keywords=["Python", "SQL", "REST APIs"],
                )
            ),
            job_research_model=FakeStructuredModel(strong_job),
        )

        self.assertEqual(result.routing_decision, "STRONG_MATCH")
        self.assertIn("normal skill-gap", result.workflow_reason)
        self.assertGreaterEqual(result.job_match.overall_match_score, 70)

    def test_needs_improvement_routing(self) -> None:
        weak_resume = ResumeAnalysis(
            candidate_name="Synthetic Partial Candidate",
            education=["BSc Information Technology"],
            technical_skills=["Frontend development"],
            programming_languages=["JavaScript"],
            frameworks_and_libraries=["React"],
            databases=["MongoDB"],
            tools_and_technologies=["Git"],
            projects=["Synthetic dashboard project"],
            certifications=[],
            experience=["Developer with 1 year of experience"],
            soft_skills=["Teamwork"],
            missing_information=[],
            important_keywords=["JavaScript", "React", "MongoDB"],
        )
        weak_job = JobResearch(
            company_name="Synthetic Engineering",
            job_title="Backend Python Developer",
            job_type="Full-time",
            location="Remote",
            experience_required="5 years",
            education_requirements=["Bachelor's degree in Computer Science"],
            required_skills=["Python", "SQL", "REST APIs", "Kubernetes"],
            preferred_skills=["Docker", "Redis"],
            responsibilities=["Build distributed APIs"],
            technologies=["Python", "PostgreSQL", "Docker", "AWS"],
            important_keywords=["Python", "SQL", "Kubernetes", "Docker"],
            salary_information="Not specified",
            application_information="Apply online",
            missing_information=[],
        )

        result = run_career_workflow(
            resume_text="Synthetic partial resume",
            job_description="Synthetic backend job",
            resume_model=FakeStructuredModel(weak_resume),
            career_model=FakeStructuredModel(
                CareerAnalysis(
                    job_title="Backend Python Developer",
                    required_skills=["Python", "SQL", "REST APIs", "Kubernetes"],
                    preferred_skills=["Docker", "Redis"],
                    experience_required="5 years",
                    responsibilities=["Build distributed APIs"],
                    education_requirements=["Bachelor's degree"],
                    important_keywords=["Python", "SQL", "Kubernetes"],
                )
            ),
            job_research_model=FakeStructuredModel(weak_job),
        )

        self.assertEqual(result.routing_decision, "NEEDS_IMPROVEMENT")
        self.assertIn("stronger skill-gap", result.workflow_reason)
        self.assertLess(result.job_match.overall_match_score, 70)
        self.assertTrue(result.skill_gap.missing_required_skills)
        self.assertTrue(result.skill_gap.skill_priorities)


if __name__ == "__main__":
    unittest.main()
