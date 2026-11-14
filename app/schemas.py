"""Pydantic schemas for the Secure RAG API.

All request models use extra='forbid' to reject untrusted or injected fields (e.g., 'tenant')
with HTTP 422.
"""

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    """Liveness probe response model."""

    model_config = ConfigDict(extra="forbid")
    status: str = "ok"


class IngestRequest(BaseModel):
    """Document ingestion request model."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(..., min_length=1, max_length=200, description="Document title")
    text: str = Field(..., min_length=1, max_length=80000, description="Document body plain text")


class IngestResponse(BaseModel):
    """Document ingestion response model."""

    model_config = ConfigDict(extra="forbid")

    document_id: str
    chunk_count: int


class QueryRequest(BaseModel):
    """Question answering query request model."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., min_length=1, max_length=2000, description="User question")


class SourceItem(BaseModel):
    """Retrieved source citation item."""

    model_config = ConfigDict(extra="forbid")

    label: str = Field(..., description="Citation label (e.g. S1)")
    document_id: str = Field(..., description="Parent document identifier")
    chunk: int = Field(..., description="Chunk position index")
    title: str = Field(..., description="Document title")


class QueryResponse(BaseModel):
    """Question answering query response model."""

    model_config = ConfigDict(extra="forbid")

    answer: str
    sources: list[SourceItem] = Field(default_factory=list)


class DeleteResponse(BaseModel):
    """Document deletion response model."""

    model_config = ConfigDict(extra="forbid")

    deleted: bool = True
