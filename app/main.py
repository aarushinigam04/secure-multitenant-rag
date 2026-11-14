"""FastAPI application entrypoint for Secure Multi-Tenant RAG Assistant."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import get_settings
from app.schemas import HealthResponse


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Validate settings and initialize resources on application startup."""
    # Eagerly validate configuration and fail fast if invalid
    get_settings()
    yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    application = FastAPI(
        title="Secure Multi-Tenant RAG Assistant",
        description=(
            "Reference implementation of a tenant-isolated, grounded RAG assistant "
            "following zero-trust security boundaries."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    @application.get(
        "/health",
        response_model=HealthResponse,
        summary="Public Liveness Probe",
        description="Public endpoint to check API process liveness. Never queries DB or Ollama.",
        tags=["System"],
    )
    def health_check() -> HealthResponse:
        """Process liveness probe."""
        return HealthResponse(status="ok")

    return application


app = create_app()
