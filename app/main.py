"""FastAPI application entrypoint for Secure Multi-Tenant RAG Assistant.

Implements the complete architecture pipeline with security hardening:
1. 128 KiB request-body cap middleware (HTTP 413).
2. Defensive response headers middleware (X-Content-Type-Options: nosniff, Cache-Control: no-store).
3. Max 80,000 chars & max 100 chunks per document enforcement (HTTP 422).
4. Tenant chunk quota (10,000 chunks/tenant) enforcement (HTTP 409).
5. Per-key sliding-window rate limiting (HTTP 429).
6. Metadata-only structured JSON audit logging (zero secrets, text, questions, or answers).
7. Tenant-scoped SQLite storage and Ollama integration with clean 503 error handling.
"""

import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse

from app.audit import log_delete, log_ingest, log_model_failure, log_query
from app.auth import CallerIdentity, require_admin, require_reader_or_admin
from app.chunking import chunk_text
from app.config import Settings, get_settings
from app.grounding import (
    ABSTENTION_MESSAGE,
    SYSTEM_PROMPT,
    build_source_items,
    format_untrusted_context,
    format_user_message,
    validate_citations,
)
from app.ollama_client import OllamaClient, OllamaError
from app.rate_limit import enforce_rate_limit
from app.retrieval import rank_chunks
from app.schemas import (
    DeleteResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from app.storage import ChunkRecord, SQLiteStorage

MAX_REQUEST_BODY_BYTES = 131072  # 128 KiB
MAX_CHUNKS_PER_DOCUMENT = 100
MAX_CHUNKS_PER_TENANT = 10000


def get_storage(settings: Settings = Depends(get_settings)) -> SQLiteStorage:
    """Dependency provider for SQLiteStorage instance."""
    return SQLiteStorage(settings.rag_db_path)


def get_ollama_client(settings: Settings = Depends(get_settings)) -> OllamaClient:
    """Dependency provider for OllamaClient instance."""
    return OllamaClient(base_url=settings.ollama_url)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Validate settings and initialize resources on application startup."""
    settings = get_settings()
    storage = SQLiteStorage(settings.rag_db_path)
    storage.init_db()
    yield


def create_app() -> FastAPI:
    """Create and configure the hardened FastAPI application."""
    tags_metadata = [
        {
            "name": "System",
            "description": "Liveness and health monitoring endpoints. Never query DB or model.",
        },
        {
            "name": "Documents",
            "description": "Tenant-isolated document ingestion and deletion. Admin role required.",
        },
        {
            "name": "Query",
            "description": "Grounded question answering with tenant isolation and citation safety.",
        },
    ]

    application = FastAPI(
        title="Secure Multi-Tenant RAG Assistant",
        description=(
            "Reference implementation of a tenant-isolated, grounded RAG assistant.\n\n"
            "**Architecture Principle:** Authenticate → Authorize → Retrieve → Ground → "
            "Answer → Audit.\n"
            "Security boundaries live in the application and storage layers, "
            "never in the LLM prompt."
        ),
        version="1.0.0",
        openapi_tags=tags_metadata,
        lifespan=lifespan,
    )

    # -----------------------------------------------------------------------
    # Middlewares: Request Size Cap & Defensive Security Headers
    # -----------------------------------------------------------------------
    @application.middleware("http")
    async def request_body_cap_middleware(request: Request, call_next) -> Response:  # type: ignore[no-untyped-def]
        """Enforce 128 KiB (131,072 bytes) request body limit returning HTTP 413."""
        content_length = request.headers.get("content-length")
        if content_length:
            try:
                if int(content_length) > MAX_REQUEST_BODY_BYTES:
                    return JSONResponse(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        content={"detail": "Request body exceeds maximum limit of 128 KiB"},
                    )
            except ValueError:
                pass

        body = await request.body()
        if len(body) > MAX_REQUEST_BODY_BYTES:
            return JSONResponse(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                content={"detail": "Request body exceeds maximum limit of 128 KiB"},
            )

        return await call_next(request)  # type: ignore[no-any-return]

    @application.middleware("http")
    async def security_headers_middleware(request: Request, call_next) -> Response:  # type: ignore[no-untyped-def]
        """Add defensive HTTP response headers."""
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Frame-Options"] = "DENY"
        return response  # type: ignore[no-any-return]

    # -----------------------------------------------------------------------
    # Exception Handlers
    # -----------------------------------------------------------------------
    @application.exception_handler(OllamaError)
    async def ollama_error_handler(request: Request, exc: OllamaError) -> Response:
        """Map all Ollama model service failures to HTTP 503 and log metadata."""
        log_model_failure(tenant="unknown", model="unknown", error_type=exc.__class__.__name__)
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"detail": f"Model service error: {exc}"},
        )

    # -----------------------------------------------------------------------
    # Routes
    # -----------------------------------------------------------------------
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

    @application.post(
        "/documents",
        response_model=IngestResponse,
        status_code=status.HTTP_201_CREATED,
        summary="Ingest Document",
        description="Chunk, embed, and store document under authenticated tenant. Admin only.",
        tags=["Documents"],
        dependencies=[Depends(enforce_rate_limit)],
    )
    async def ingest_document(
        request: IngestRequest,
        identity: CallerIdentity = Depends(require_admin),
        storage: SQLiteStorage = Depends(get_storage),
        ollama: OllamaClient = Depends(get_ollama_client),
        settings: Settings = Depends(get_settings),
    ) -> IngestResponse:
        """Ingest text document, split into chunks, generate embeddings, and commit atomically."""
        start_time = time.time()
        doc_id = str(uuid.uuid4())
        chunks = chunk_text(request.text)

        # Enforce max 100 chunks per document
        if len(chunks) > MAX_CHUNKS_PER_DOCUMENT:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Document exceeds maximum limit of {MAX_CHUNKS_PER_DOCUMENT} chunks",
            )

        # Enforce tenant chunk quota (max 10,000 chunks)
        current_chunks = storage.get_tenant_chunk_count(identity.tenant)
        if current_chunks + len(chunks) > MAX_CHUNKS_PER_TENANT:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Tenant chunk quota exceeded: current {current_chunks} + "
                    f"new {len(chunks)} > {MAX_CHUNKS_PER_TENANT}"
                ),
            )

        # Generate embeddings before database transaction
        chunk_records: list[ChunkRecord] = []
        for pos, chunk_str in enumerate(chunks):
            embedding = await ollama.get_embedding(chunk_str, settings.rag_embed_model)
            chunk_records.append(ChunkRecord(position=pos, content=chunk_str, embedding=embedding))

        # Commit document + chunks atomically
        storage.insert_document_and_chunks(
            tenant=identity.tenant,
            document_id=doc_id,
            title=request.title,
            chunks=chunk_records,
            embedding_model=settings.rag_embed_model,
        )

        duration_ms = (time.time() - start_time) * 1000
        log_ingest(identity.tenant, doc_id, len(chunks), duration_ms)

        return IngestResponse(document_id=doc_id, chunk_count=len(chunks))

    @application.delete(
        "/documents/{document_id}",
        response_model=DeleteResponse,
        summary="Delete Document",
        description="Delete a document and all cascaded chunks within caller tenant. Admin only.",
        tags=["Documents"],
        dependencies=[Depends(enforce_rate_limit)],
    )
    def delete_document(
        document_id: str,
        identity: CallerIdentity = Depends(require_admin),
        storage: SQLiteStorage = Depends(get_storage),
    ) -> DeleteResponse:
        """Delete document belonging to caller tenant; returns 404 if not found or cross-tenant."""
        start_time = time.time()
        deleted = storage.delete_document(identity.tenant, document_id)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Document not found or does not belong to your tenant",
            )

        duration_ms = (time.time() - start_time) * 1000
        log_delete(identity.tenant, document_id, duration_ms)

        return DeleteResponse(deleted=True)

    @application.post(
        "/query",
        response_model=QueryResponse,
        summary="Query Knowledge Base",
        description="Answer question using tenant-scoped knowledge. Reader or Admin.",
        tags=["Query"],
        dependencies=[Depends(enforce_rate_limit)],
    )
    async def query_knowledge_base(
        request: QueryRequest,
        identity: CallerIdentity = Depends(require_reader_or_admin),
        storage: SQLiteStorage = Depends(get_storage),
        ollama: OllamaClient = Depends(get_ollama_client),
        settings: Settings = Depends(get_settings),
    ) -> QueryResponse:
        """Answer question using grounded retrieval from caller tenant's documents."""
        start_time = time.time()

        # 1. Embed query
        query_embedding = await ollama.get_embedding(request.question, settings.rag_embed_model)

        # 2. Retrieve chunks for caller tenant
        candidate_chunks = storage.get_chunks_for_tenant(identity.tenant, settings.rag_embed_model)

        # 3. Score and rank candidates by cosine similarity
        scored_chunks = rank_chunks(
            query_vector=query_embedding,
            candidate_chunks=candidate_chunks,
            threshold=settings.rag_similarity_threshold,
            top_k=5,
        )

        # 4. Abstain if no candidates meet similarity threshold
        if len(scored_chunks) == 0:
            duration_ms = (time.time() - start_time) * 1000
            log_query(identity.tenant, source_count=0, duration_ms=duration_ms)
            return QueryResponse(answer=ABSTENTION_MESSAGE, sources=[])

        # 5. Format JSON untrusted excerpt context
        context_json = format_untrusted_context(scored_chunks)
        user_msg = format_user_message(request.question, context_json)

        # 6. Call Ollama chat completion
        raw_answer = await ollama.chat(SYSTEM_PROMPT, user_msg, settings.rag_chat_model)

        # 7. Validate citations against retrieved source count
        _is_valid, final_answer = validate_citations(raw_answer, len(scored_chunks))
        sources = build_source_items(scored_chunks)

        duration_ms = (time.time() - start_time) * 1000
        log_query(identity.tenant, source_count=len(sources), duration_ms=duration_ms)

        return QueryResponse(answer=final_answer, sources=sources)

    return application


app = create_app()
