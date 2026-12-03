"""Offline tests for the deterministic Interview Agent."""

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.agents.interview_agent import InterviewPreparation
from app.agents.job_research_agent import JobResearch
from app.agents.resume_analyzer_agent import ResumeAnalysis
from app.agents.skill_gap_agent import SkillGapResult
from app.graph.interview_graph import prepare_interview


class InterviewAgentTest(unittest.TestCase):
    def setUp(self) -> None:
        self.candidate = ResumeAnalysis(
            candidate_name="Generic Candidate",
            education=["BSc Computer Science"],
            technical_skills=["Backend development", "REST APIs"],
            programming_languages=["Python", "SQL"],
            frameworks_and_libraries=["Django", "FastAPI"],
            databases=["PostgreSQL"],
            tools_and_technologies=["Git", "Docker"],
            projects=["Inventory API", "Data Dashboard"],
            certifications=[],
            experience=["Software Developer with 4 years of experience"],
            soft_skills=["Communication", "Teamwork"],
            missing_information=[],
            important_keywords=["Python", "Django", "PostgreSQL", "Docker"],
        )
        self.job = JobResearch(
            company_name="Generic Software",
            job_title="Python Django Developer",
            job_type="Full-time",
            location="Remote",
            experience_required="3+ years",
            education_requirements=["Bachelor's degree in Computer Science"],
            required_skills=["Python", "Django", "REST APIs", "PostgreSQL"],
            preferred_skills=["Docker", "Redis"],
            responsibilities=["Build APIs", "Maintain backend services"],
            technologies=["Python", "Django", "PostgreSQL", "Redis", "Docker"],
            important_keywords=["Python", "Django", "PostgreSQL", "Docker"],
            salary_information="Not specified",
            application_information="Submit an application",
            missing_information=[],
        )

    def test_complete_candidate_and_job_data(self) -> None:
        skill_gap = SkillGapResult(
            overall_skill_gap_score=30,
            matched_skills=["Python", "Django", "PostgreSQL"],
            missing_required_skills=["REST APIs"],
            missing_preferred_skills=["Redis"],
            missing_technologies=["Docker"],
            skill_priorities=[],
            learning_recommendations=[],
            strengths=["Matches core backend skills"],
            summary="A small skill gap remains",
        )

        result = prepare_interview(
            candidate_profile=self.candidate,
            job_profile=self.job,
            skill_gap=skill_gap,
        )

        self.assertIsInstance(result, InterviewPreparation)
        self.assertEqual(result.role, "Python Django Developer")
        self.assertTrue(result.technical_questions)
        self.assertTrue(result.hr_questions)
        self.assertTrue(result.project_questions)
        self.assertTrue(result.skill_gap_questions)
        self.assertIn("Python", result.retrieved_topics)
        self.assertIn("Django", result.retrieved_topics)
        technical_text = " ".join(
            question.question for question in result.technical_questions
        )
        self.assertIn("Python", technical_text)
        project_text = " ".join(
            question.question for question in result.project_questions
        )
        self.assertIn("Inventory API", project_text)

    def test_skill_gap_questions_use_actual_missing_skills(self) -> None:
        skill_gap = SkillGapResult(
            overall_skill_gap_score=77,
            matched_skills=["Python"],
            missing_required_skills=["Django", "REST APIs"],
            missing_preferred_skills=["Redis"],
            missing_technologies=["Docker", "PostgreSQL"],
            skill_priorities=[],
            learning_recommendations=[],
            strengths=["Has Python"],
            summary="Several skills are missing",
        )

        result = prepare_interview(
            candidate_profile=self.candidate,
            job_profile=self.job,
            skill_gap=skill_gap,
        )

        gap_questions = " ".join(
            question.question for question in result.skill_gap_questions
        )
        for missing in (
            "Django",
            "REST APIs",
            "Redis",
            "Docker",
            "PostgreSQL",
        ):
            self.assertIn(missing, gap_questions)

    def test_python_and_sql_requirements_retrieve_both_topics(self) -> None:
        job = self.job.model_copy(
            update={
                "job_title": "Python SQL Developer",
                "required_skills": ["Python", "SQL"],
                "preferred_skills": [],
                "technologies": ["Python", "SQL"],
            }
        )
        skill_gap = SkillGapResult(
            overall_skill_gap_score=100,
            matched_skills=[],
            missing_required_skills=["Python", "SQL"],
            missing_preferred_skills=[],
            missing_technologies=[],
            skill_priorities=[],
            learning_recommendations=[],
            strengths=[],
            summary="Both required skills are missing",
        )

        result = prepare_interview(
            job_profile=job,
            skill_gap=skill_gap,
        )

        self.assertIn("Python", result.retrieved_topics)
        self.assertIn("SQL", result.retrieved_topics)
        technical_text = " ".join(
            question.question for question in result.technical_questions
        )
        self.assertIn("generators", technical_text)
        self.assertIn("joins", technical_text)

    def test_django_and_fastapi_requirements_retrieve_both_topics(self) -> None:
        job = self.job.model_copy(
            update={
                "job_title": "Django FastAPI Developer",
                "required_skills": ["Django", "FastAPI"],
                "preferred_skills": [],
                "technologies": ["Django", "FastAPI"],
            }
        )

        result = prepare_interview(job_profile=job)

        self.assertIn("Django", result.retrieved_topics)
        self.assertIn("FastAPI", result.retrieved_topics)

    def test_python_skill_gap_question_uses_actual_missing_skill(self) -> None:
        skill_gap = SkillGapResult(
            overall_skill_gap_score=70,
            matched_skills=[],
            missing_required_skills=["Python"],
            missing_preferred_skills=[],
            missing_technologies=[],
            skill_priorities=[],
            learning_recommendations=[],
            strengths=[],
            summary="Python is missing",
        )

        result = prepare_interview(
            candidate_profile=None,
            job_profile=self.job,
            skill_gap=skill_gap,
        )

        self.assertTrue(
            any(
                "Python" in question.question
                and question.category == "Skill Gap"
                for question in result.skill_gap_questions
            )
        )

    def test_unknown_requirements_do_not_crash_or_invent_retrieval(self) -> None:
        job = self.job.model_copy(
            update={
                "job_title": "Quantum Lithography Specialist",
                "required_skills": ["Quantum Lithography", "Nanophotonics"],
                "preferred_skills": [],
                "technologies": ["Photonic Etching"],
            }
        )

        result = prepare_interview(
            candidate_profile=None,
            job_profile=job,
            skill_gap=None,
        )

        self.assertEqual(result.retrieved_topics, [])
        self.assertTrue(result.technical_questions)
        self.assertTrue(result.hr_questions)

    def test_missing_empty_information_is_safe(self) -> None:
        result = prepare_interview()

        self.assertIsInstance(result, InterviewPreparation)
        self.assertEqual(result.role, "Not specified")
        self.assertTrue(result.hr_questions)
        self.assertTrue(result.project_questions)
        self.assertEqual(result.technical_questions, [])
        self.assertEqual(result.skill_gap_questions, [])
        self.assertTrue(result.recommended_focus_areas)


if __name__ == "__main__":
    unittest.main()
