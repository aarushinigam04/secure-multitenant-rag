"""FastAPI application entrypoint for Secure Multi-Tenant RAG Assistant.

Implements the core end-to-end RAG pipeline:
1. Ingest (Admin only): Text chunking, embedding generation, atomic SQLite commit.
2. Query (Reader/Admin): Question embedding, tenant-scoped cosine retrieval, threshold gating,
   abstention without chat call, untrusted JSON excerpt encoding, Section 25 prompt,
   and citation validation with reliability fallback.
3. Delete (Admin only): Tenant-scoped document deletion with cascade to all chunks.
"""

import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse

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
    # Eagerly initialize SQLite schema on startup
    storage = SQLiteStorage(settings.rag_db_path)
    storage.init_db()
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

    @application.exception_handler(OllamaError)
    async def ollama_error_handler(request: Request, exc: OllamaError) -> Response:
        """Map all Ollama model service failures to HTTP 503."""
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"detail": f"Model service error: {exc}"},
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

    @application.post(
        "/documents",
        response_model=IngestResponse,
        status_code=status.HTTP_201_CREATED,
        summary="Ingest Document",
        description="Chunk, embed, and store document under authenticated tenant. Admin only.",
        tags=["Documents"],
    )
    async def ingest_document(
        request: IngestRequest,
        identity: CallerIdentity = Depends(require_admin),
        storage: SQLiteStorage = Depends(get_storage),
        ollama: OllamaClient = Depends(get_ollama_client),
        settings: Settings = Depends(get_settings),
    ) -> IngestResponse:
        """Ingest text document, split into chunks, generate embeddings, and commit atomically."""
        doc_id = str(uuid.uuid4())
        chunks = chunk_text(request.text)

        # Generate embeddings for all chunks BEFORE attempting database writes
        chunk_records: list[ChunkRecord] = []
        for pos, chunk_str in enumerate(chunks):
            embedding = await ollama.get_embedding(chunk_str, settings.rag_embed_model)
            chunk_records.append(
                ChunkRecord(position=pos, content=chunk_str, embedding=embedding)
            )

        # Commit document and chunks in a single atomic transaction
        storage.insert_document_and_chunks(
            tenant=identity.tenant,
            document_id=doc_id,
            title=request.title,
            chunks=chunk_records,
            embedding_model=settings.rag_embed_model,
        )

        return IngestResponse(document_id=doc_id, chunk_count=len(chunks))

    @application.delete(
        "/documents/{document_id}",
        response_model=DeleteResponse,
        summary="Delete Document",
        description="Delete a document and all cascaded chunks within caller tenant. Admin only.",
        tags=["Documents"],
    )
    def delete_document(
        document_id: str,
        identity: CallerIdentity = Depends(require_admin),
        storage: SQLiteStorage = Depends(get_storage),
    ) -> DeleteResponse:
        """Delete document belonging to caller tenant; returns 404 if not found or cross-tenant."""
        deleted = storage.delete_document(identity.tenant, document_id)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Document not found or does not belong to your tenant",
            )
        return DeleteResponse(deleted=True)

    @application.post(
        "/query",
        response_model=QueryResponse,
        summary="Query Knowledge Base",
        description="Answer question using tenant-scoped knowledge. Reader or Admin.",
        tags=["Query"],
    )
    async def query_knowledge_base(
        request: QueryRequest,
        identity: CallerIdentity = Depends(require_reader_or_admin),
        storage: SQLiteStorage = Depends(get_storage),
        ollama: OllamaClient = Depends(get_ollama_client),
        settings: Settings = Depends(get_settings),
    ) -> QueryResponse:
        """Answer question using grounded retrieval from caller tenant's documents."""
        # 1. Embed query
        query_embedding = await ollama.get_embedding(request.question, settings.rag_embed_model)

        # 2. Retrieve chunks belonging only to caller tenant matching current model
        candidate_chunks = storage.get_chunks_for_tenant(
            identity.tenant, settings.rag_embed_model
        )

        # 3. Score and rank candidates by cosine similarity
        scored_chunks = rank_chunks(
            query_vector=query_embedding,
            candidate_chunks=candidate_chunks,
            threshold=settings.rag_similarity_threshold,
            top_k=5,
        )

        # 4. Abstain if no candidates meet similarity threshold
        if len(scored_chunks) == 0:
            return QueryResponse(answer=ABSTENTION_MESSAGE, sources=[])

        # 5. Format JSON untrusted excerpt context
        context_json = format_untrusted_context(scored_chunks)
        user_msg = format_user_message(request.question, context_json)

        # 6. Call Ollama chat completion
        raw_answer = await ollama.chat(SYSTEM_PROMPT, user_msg, settings.rag_chat_model)

        # 7. Validate citations against retrieved source count
        _is_valid, final_answer = validate_citations(raw_answer, len(scored_chunks))
        sources = build_source_items(scored_chunks)

        return QueryResponse(answer=final_answer, sources=sources)

    return application


app = create_app()
