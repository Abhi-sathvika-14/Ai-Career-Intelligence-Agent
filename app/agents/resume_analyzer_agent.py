"""Resume Analyzer Agent using LangChain and Pydantic."""

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


class ResumeAnalysis(BaseModel):
    """Structured information extracted from a resume."""

    candidate_name: str = Field(description="Candidate name")
    education: list[str] = Field(description="Degrees, schools, and education details")
    technical_skills: list[str] = Field(description="General technical skills")
    programming_languages: list[str] = Field(description="Programming languages")
    frameworks_and_libraries: list[str] = Field(description="Frameworks and libraries")
    databases: list[str] = Field(description="Database technologies")
    tools_and_technologies: list[str] = Field(description="Developer tools and technologies")
    projects: list[str] = Field(description="Projects described in the resume")
    certifications: list[str] = Field(description="Professional certifications")
    experience: list[str] = Field(description="Work experience entries")
    soft_skills: list[str] = Field(description="Communication and other soft skills")
    missing_information: list[str] = Field(description="Clearly missing resume information")
    important_keywords: list[str] = Field(description="Important resume keywords")


class ResumeAnalyzerAgent:
    """Analyzes resume text and returns a structured ResumeAnalysis."""

    def __init__(self, model: Any | None = None) -> None:
        # Load environment variables for the live model without hard-coding secrets.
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
        """Build a prompt-and-model chain that returns the Pydantic schema."""
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a resume analysis assistant. Extract only information "
                    "supported by the resume. Use concise language. For information "
                    "that is absent, use an empty list or 'Not specified'.",
                ),
                (
                    "human",
                    "Analyze this resume:\n\n{resume_text}",
                ),
            ]
        )

        structured_model = self.model.with_structured_output(ResumeAnalysis)
        return prompt | structured_model

    def analyze(self, resume_text: str) -> ResumeAnalysis:
        """Return structured career information for one resume."""
        if not resume_text or not resume_text.strip():
            raise ValueError("resume_text must not be empty")

        result = self.build_chain().invoke({"resume_text": resume_text})
        if isinstance(result, ResumeAnalysis):
            return result

        return ResumeAnalysis.model_validate(result)
