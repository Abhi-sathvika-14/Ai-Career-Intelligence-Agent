"""FastAPI application setup and basic service endpoints."""

import logging

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes.career import router as career_router
from app.api.routes.interview import router as interview_router
from app.api.routes.job_matching import router as job_matching_router
from app.api.routes.job_research import router as job_research_router
from app.api.routes.resume import router as resume_router
from app.api.routes.skill_gap import router as skill_gap_router
from app.api.routes.workflow import router as workflow_router

logger = logging.getLogger(__name__)

api_app = FastAPI(
    title="AI Career Intelligence & Job Matching Agent",
    description="Backend API foundation for the AI career-analysis workflow.",
    version="1.0.0",
)
api_app.include_router(career_router)
api_app.include_router(interview_router)
api_app.include_router(job_matching_router)
api_app.include_router(job_research_router)
api_app.include_router(resume_router)
api_app.include_router(skill_gap_router)
api_app.include_router(workflow_router)


@api_app.exception_handler(Exception)
async def handle_unexpected_exception(
    request: Request,
    error: Exception,
) -> JSONResponse:
    """Return a safe response for unexpected internal failures."""
    logger.error("Unhandled API exception (%s)", type(error).__name__)
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected error occurred."},
    )


@api_app.get("/", summary="Identify the application")
def read_root() -> dict[str, str]:
    """Return a short identifier for this application."""
    return {"application": "AI Career Intelligence & Job Matching Agent"}


@api_app.get("/health", summary="Check service health")
def health_check() -> dict[str, str]:
    """Return the service health status."""
    return {"status": "ok", "service": "ai-career-agent"}


app = CORSMiddleware(
    app=api_app,
    allow_origins=["http://127.0.0.1:5500"],
    allow_methods=["POST"],
    allow_headers=["Content-Type"],
)
