"""Job Research Agent using LangChain and Pydantic."""

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


class JobResearch(BaseModel):
    """Structured information extracted from a job description or posting."""

    company_name: str = Field(description="Company or 'Not specified'")
    job_title: str = Field(description="Job title or 'Not specified'")
    job_type: str = Field(description="Employment type such as full-time or contract")
    location: str = Field(description="Job location or work arrangement")
    experience_required: str = Field(description="Required experience in years or level")
    education_requirements: list[str] = Field(description="Education or certification requirements")
    required_skills: list[str] = Field(description="Required skills")
    preferred_skills: list[str] = Field(description="Preferred or nice-to-have skills")
    responsibilities: list[str] = Field(description="Main job responsibilities")
    technologies: list[str] = Field(description="Technologies, platforms, and tools")
    important_keywords: list[str] = Field(description="Important hiring keywords")
    salary_information: str = Field(description="Salary or 'Not specified'")
    application_information: str = Field(description="Application process or 'Not specified'")
    missing_information: list[str] = Field(description="Clearly missing job-posting information")


class JobResearchAgent:
    """Analyzes a job posting and returns a structured JobResearch."""

    def __init__(self, model: Any | None = None) -> None:
        # Load environment variables for live use; tests can inject a mock model.
        project_root = Path(__file__).resolve().parents[2]
        load_dotenv(project_root / ".env")
        self.model = model or self._create_default_model()

    def _create_default_model(self) -> Any:
        """Create the configured ChatOpenAI model."""
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY is not configured. "
                "Set it in the project .env file before using the live agent."
            )

        model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        return ChatOpenAI(model=model_name, api_key=api_key)

    def build_chain(self) -> Any:
        """Build a prompt-and-model chain for structured job research."""
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a job research assistant. Extract only information "
                    "supported by the posting. Use 'Not specified' for missing "
                    "string fields, empty lists for missing list fields, and list "
                    "any important omissions in missing_information.",
                ),
                (
                    "human",
                    "Analyze this job description or posting:\n\n{job_posting}",
                ),
            ]
        )

        structured_model = self.model.with_structured_output(JobResearch)
        return prompt | structured_model

    def analyze(self, job_posting: str) -> JobResearch:
        """Return structured information for one job posting."""
        if not job_posting or not job_posting.strip():
            raise ValueError("job_posting must not be empty")

        result = self.build_chain().invoke({"job_posting": job_posting})
        if isinstance(result, JobResearch):
            return result

        return JobResearch.model_validate(result)
