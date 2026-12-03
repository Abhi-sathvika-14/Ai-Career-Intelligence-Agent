"""Deterministic Interview Agent using Pydantic."""

import asyncio
import logging
import os
from collections.abc import Callable

from pydantic import BaseModel, Field

from app.agents.job_matching_agent import JobMatchResult
from app.agents.job_research_agent import JobResearch
from app.agents.resume_analyzer_agent import ResumeAnalysis
from app.agents.skill_gap_agent import SkillGapResult
from app.mcp.client import MCPClientAdapter
from app.rag.retriever import RetrievedKnowledge, Retriever, create_retriever


logger = logging.getLogger(__name__)


class InterviewQuestion(BaseModel):
    """One structured interview preparation question."""

    question: str
    category: str = Field(pattern="^(Technical|HR|Project|Skill Gap)$")
    difficulty: str = Field(pattern="^(Easy|Medium|Hard)$")
    reason: str


class InterviewPreparation(BaseModel):
    """Structured interview preparation based on candidate and job data."""

    role: str
    technical_questions: list[InterviewQuestion]
    hr_questions: list[InterviewQuestion]
    project_questions: list[InterviewQuestion]
    skill_gap_questions: list[InterviewQuestion]
    preparation_topics: list[str]
    recommended_focus_areas: list[str]
    retrieved_topics: list[str] = Field(default_factory=list)


def _clean_items(items: list[str] | None) -> list[str]:
    """Remove empty and duplicate values while preserving order."""
    unique: dict[str, str] = {}
    for item in items or []:
        cleaned = item.strip()
        if cleaned:
            unique.setdefault(cleaned.lower(), cleaned)
    return list(unique.values())


class InterviewAgent:
    """Creates deterministic interview preparation from structured profiles."""

    def __init__(
        self,
        mcp_client_factory: Callable[[], MCPClientAdapter] | None = None,
    ) -> None:
        self.rag_mode = os.environ.get("INTERVIEW_RAG_MODE", "direct").strip().casefold()
        if self.rag_mode not in {"direct", "mcp"}:
            raise ValueError(
                "INTERVIEW_RAG_MODE must be either 'direct' or 'mcp'"
            )
        self.retriever: Retriever = create_retriever()
        self._mcp_client_factory = (
            mcp_client_factory or MCPClientAdapter.for_local_server
        )

    def retrieve_knowledge(
        self,
        candidate: ResumeAnalysis | None,
        job: JobResearch | None,
        skill_gap: SkillGapResult | None,
    ) -> list[RetrievedKnowledge]:
        """Retrieve interview context through MCP or the configured direct retriever.

        MCP mode falls back to the direct retriever if the MCP request fails and
        logs the failure so the fallback is observable.
        """
        query_items: list[str] = []
        if job is not None:
            query_items.extend([job.job_title, *job.required_skills])
            query_items.extend(job.preferred_skills)
            query_items.extend(job.technologies)
        if skill_gap is not None:
            query_items.extend(skill_gap.missing_required_skills)
            query_items.extend(skill_gap.missing_preferred_skills)
            query_items.extend(skill_gap.missing_technologies)
        if candidate is not None:
            query_items.extend(candidate.technical_skills)
            query_items.extend(candidate.programming_languages)
            query_items.extend(candidate.frameworks_and_libraries)
            query_items.extend(candidate.databases)
            query_items.extend(candidate.tools_and_technologies)

        query = " ".join(_clean_items(query_items))
        if not query:
            return []

        if self.rag_mode == "mcp":
            try:
                return asyncio.run(self._retrieve_knowledge_via_mcp(query))
            except Exception as error:
                logger.warning(
                    "MCP interview retrieval failed; falling back to direct "
                    "retrieval (%s: %s)",
                    type(error).__name__,
                    error,
                )

        return self.retriever.retrieve(query, top_k=5)

    async def _retrieve_knowledge_via_mcp(
        self,
        query: str,
    ) -> list[RetrievedKnowledge]:
        """Fetch structured knowledge using the existing MCP client adapter."""
        async with self._mcp_client_factory() as client:
            return await client.retrieve_knowledge(query, top_k=5)

    def prepare(
        self,
        candidate: ResumeAnalysis | None,
        job: JobResearch | None,
        skill_gap: SkillGapResult | None,
        job_match: JobMatchResult | None = None,
        retrieved_knowledge: list[RetrievedKnowledge] | None = None,
    ) -> InterviewPreparation:
        candidate = candidate or ResumeAnalysis(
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
            missing_information=["Candidate information is missing"],
            important_keywords=[],
        )
        job = job or JobResearch(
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
            missing_information=["Job information is missing"],
        )
        skill_gap = skill_gap or SkillGapResult(
            overall_skill_gap_score=0,
            matched_skills=[],
            missing_required_skills=[],
            missing_preferred_skills=[],
            missing_technologies=[],
            skill_priorities=[],
            learning_recommendations=[],
            strengths=[],
            summary="Skill-gap information is missing",
        )
        if retrieved_knowledge is None:
            retrieved_knowledge = self.retrieve_knowledge(
                candidate=candidate,
                job=job,
                skill_gap=skill_gap,
            )

        role = job.job_title if job.job_title.strip() else "Not specified"

        technical_questions: list[InterviewQuestion] = []
        required_skills = _clean_items(job.required_skills)
        technologies = _clean_items(job.technologies)
        knowledge_by_topic = {
            result.topic.casefold(): result
            for result in retrieved_knowledge
        }
        covered_topics: set[str] = set()

        def add_technical_question(
            subject: str,
            question: str,
            reason: str,
        ) -> None:
            knowledge = knowledge_by_topic.get(subject.casefold())
            if knowledge is not None:
                concepts = [
                    keyword
                    for keyword in knowledge.keywords
                    if keyword.casefold() not in knowledge.topic.casefold()
                ][:3]
                concept_text = (
                    f" concepts such as {', '.join(concepts)}" if concepts else ""
                )
                question = (
                    f"How would you apply {knowledge.topic}{concept_text} "
                    "in a production application?"
                )
                reason = (
                    f"Retrieved {knowledge.topic} interview knowledge informs "
                    "this job requirement."
                )
                covered_topics.add(knowledge.topic.casefold())
            technical_questions.append(
                InterviewQuestion(
                    question=question,
                    category="Technical",
                    difficulty="Medium",
                    reason=reason,
                )
            )

        for skill in required_skills[:5]:
            add_technical_question(
                subject=skill,
                question=f"Explain a practical use of {skill} in a production application.",
                reason=f"{skill} is listed as a required job skill.",
            )
        for technology in technologies[:5]:
            if technology.lower() not in {
                item.lower() for item in required_skills
            }:
                add_technical_question(
                    subject=technology,
                    question=f"How would you use {technology} to solve a backend engineering problem?",
                    reason=f"{technology} is listed in the target job technologies.",
                )

        for result in retrieved_knowledge:
            topic = result.topic
            if topic.casefold() not in covered_topics:
                concepts = [
                    keyword
                    for keyword in result.keywords
                    if keyword.casefold() not in topic.casefold()
                ][:3]
                concept_text = (
                    f" concepts such as {', '.join(concepts)}" if concepts else ""
                )
                technical_questions.append(
                    InterviewQuestion(
                        question=(
                            f"How would you apply {topic}{concept_text} "
                            "in a production application?"
                        ),
                        category="Technical",
                        difficulty="Medium",
                        reason=(
                            f"Retrieved {topic} interview knowledge informs "
                            "technical preparation for this role."
                        ),
                    )
                )
                covered_topics.add(topic.casefold())

        hr_questions = [
            InterviewQuestion(
                question=f"Why are you interested in the {role} role?",
                category="HR",
                difficulty="Easy",
                reason="The question connects the candidate's motivation to the target role.",
            ),
            InterviewQuestion(
                question="Describe a difficult team situation you handled and what you learned.",
                category="HR",
                difficulty="Medium",
                reason="The candidate's teamwork and communication style may be evaluated.",
            ),
        ]

        project_questions: list[InterviewQuestion] = []
        for project in _clean_items(candidate.projects)[:4]:
            project_questions.append(
                InterviewQuestion(
                    question=f"What technical decisions did you make in the {project} project?",
                    category="Project",
                    difficulty="Medium",
                    reason=f"{project} is present in the candidate profile.",
                )
            )
        if not project_questions:
            project_questions.append(
                InterviewQuestion(
                    question="Describe a recent software project, including its architecture and your contribution.",
                    category="Project",
                    difficulty="Medium",
                    reason="No specific candidate projects were available.",
                )
            )

        skill_gap_questions: list[InterviewQuestion] = []
        missing_items = (
            skill_gap.missing_required_skills
            + skill_gap.missing_preferred_skills
            + skill_gap.missing_technologies
        )
        for missing in _clean_items(missing_items)[:5]:
            priority = "Medium"
            for item in skill_gap.skill_priorities:
                if item.skill.lower() == missing.lower():
                    priority = "Easy" if item.priority == "Low" else "Hard" if item.priority == "High" else "Medium"
                    break
            skill_gap_questions.append(
                InterviewQuestion(
                    question=f"How would you quickly learn and apply {missing} for this role?",
                    category="Skill Gap",
                    difficulty=priority,
                    reason=f"{missing} was identified as missing in the skill-gap analysis.",
                )
            )

        preparation_topics = _clean_items(
            required_skills
            + technologies
            + skill_gap.missing_required_skills
            + skill_gap.missing_preferred_skills
            + skill_gap.missing_technologies
            + [result.topic for result in retrieved_knowledge]
        )

        recommended_focus_areas: list[str] = []
        if skill_gap.missing_required_skills:
            recommended_focus_areas.append(
                "Required skills: "
                + ", ".join(_clean_items(skill_gap.missing_required_skills))
            )
        if skill_gap.missing_preferred_skills:
            recommended_focus_areas.append(
                "Preferred skills: "
                + ", ".join(_clean_items(skill_gap.missing_preferred_skills))
            )
        if skill_gap.missing_technologies:
            recommended_focus_areas.append(
                "Technologies: "
                + ", ".join(_clean_items(skill_gap.missing_technologies))
            )
        if candidate.projects:
            recommended_focus_areas.append(
                "Prepare project stories using the STAR format"
            )
        if job_match is not None:
            recommended_focus_areas.append(
                f"Review the deterministic match score of {job_match.overall_match_score}/100"
            )
        if not recommended_focus_areas:
            recommended_focus_areas.append(
                "Review role requirements and explain existing strengths"
            )

        return InterviewPreparation(
            role=role,
            technical_questions=technical_questions,
            hr_questions=hr_questions,
            project_questions=project_questions,
            skill_gap_questions=skill_gap_questions,
            preparation_topics=preparation_topics,
            recommended_focus_areas=recommended_focus_areas,
            retrieved_topics=[
                result.topic for result in retrieved_knowledge
            ],
        )
