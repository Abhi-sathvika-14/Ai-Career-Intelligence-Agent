"""Complete career workflow API route."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import APIRouter
from pydantic import BaseModel, ValidationInfo, field_validator

from app.api.validation import validate_nonblank_text

if TYPE_CHECKING:
    from app.graph.supervisor_graph import CareerWorkflowResult

router = APIRouter(
    prefix="/api/v1/workflow",
    tags=["Workflow"],
)


class CareerWorkflowRequest(BaseModel):
    """Request body for the existing resume and job-description workflow."""

    resume_text: str
    job_description: str

    @field_validator("resume_text", "job_description")
    @classmethod
    def reject_blank_text(cls, value: str, info: ValidationInfo) -> str:
        """Reject empty and whitespace-only workflow inputs."""
        return validate_nonblank_text(value, info.field_name or "value")


def run_supervisor_workflow(
    resume_text: str,
    job_description: str,
) -> CareerWorkflowResult:
    """Run the existing Supervisor workflow without importing it at API startup."""
    from app.graph.supervisor_graph import run_career_workflow

    return run_career_workflow(
        resume_text=resume_text,
        job_description=job_description,
    )


@router.post(
    "/run",
    response_model=None,
    summary="Run the complete career workflow",
)
def run_workflow_endpoint(
    request: CareerWorkflowRequest,
) -> CareerWorkflowResult:
    """Run the Supervisor with the supplied resume and job description."""
    return run_supervisor_workflow(
        resume_text=request.resume_text,
        job_description=request.job_description,
    )
