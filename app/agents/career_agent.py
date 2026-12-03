"""Career Analysis Agent using LangChain and Pydantic."""

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


class CareerAnalysis(BaseModel):
    """Structured information extracted from a job description."""

    job_title: str = Field(description="The primary title for the role")
    required_skills: list[str] = Field(description="Skills required for the role")
    preferred_skills: list[str] = Field(description="Preferred or nice-to-have skills")
    experience_required: str = Field(description="Required experience in years or level")
    responsibilities: list[str] = Field(description="Main job responsibilities")
    education_requirements: list[str] = Field(description="Education or certification requirements")
    important_keywords: list[str] = Field(description="Important keywords and technologies")


class CareerAgent:
    """Analyzes a job description and returns a structured CareerAnalysis."""

    def __init__(self, model: Any | None = None) -> None:
        # Load environment variables without requiring API keys in source files.
        project_root = Path(__file__).resolve().parents[2]
        load_dotenv(project_root / ".env")
        self.model = model or self._create_default_model()

    def _create_default_model(self) -> Any:
        """Create the configured chat model using LangChain's current API."""
        model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY is not configured. "
                "Set it in the project .env file before using the live agent."
            )

        # ChatOpenAI is the current OpenAI chat integration and reads no keys
        # directly from source code. API credentials come from .env above.
        return ChatOpenAI(model=model_name, api_key=api_key)

    def build_chain(self) -> Any:
        """Build a prompt-and-model chain that enforces the Pydantic schema."""
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a career intelligence analyst. Extract only information "
                    "supported by the job description. Use concise, professional "
                    "language. If a field is not stated, use an empty list or a clear "
                    "value such as 'Not specified'.",
                ),
                (
                    "human",
                    "Analyze this job description:\n\n{job_description}",
                ),
            ]
        )

        structured_model = self.model.with_structured_output(CareerAnalysis)
        return prompt | structured_model

    def analyze(self, job_description: str) -> CareerAnalysis:
        """Return structured career analysis for one job description."""
        if not job_description or not job_description.strip():
            raise ValueError("job_description must not be empty")

        result = self.build_chain().invoke({"job_description": job_description})
        if isinstance(result, CareerAnalysis):
            return result

        # Some LangChain providers return mapping-shaped structured output.
        return CareerAnalysis.model_validate(result)
