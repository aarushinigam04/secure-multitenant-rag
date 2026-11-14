"""Phase 2 tests: Tenant-scoped SQLite storage and Ollama client error handling."""

import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest

from app.ollama_client import (
    OllamaClient,
    OllamaConnectionError,
    OllamaError,
    OllamaResponseError,
    OllamaTimeoutError,
)
from app.storage import ChunkRecord, SQLiteStorage

# ---------------------------------------------------------------------------
# Storage Tests
# ---------------------------------------------------------------------------


@pytest.fixture
def test_storage(tmp_path: Path) -> SQLiteStorage:
    """Create a clean isolated SQLite database in a temporary directory."""
    db_file = tmp_path / "test_rag.sqlite3"
    return SQLiteStorage(db_file)


def test_storage_composite_pk_and_tenant_isolation(test_storage: SQLiteStorage) -> None:
    """Verify composite (tenant, id) primary key and cross-tenant data isolation."""
    chunks_alpha = [
        ChunkRecord(position=0, content="Alpha text 0", embedding=[0.1, 0.2]),
        ChunkRecord(position=1, content="Alpha text 1", embedding=[0.3, 0.4]),
    ]
    chunks_beta = [
        ChunkRecord(position=0, content="Beta text 0", embedding=[0.5, 0.6]),
    ]

    # Both tenants can have identical document_id 'doc-100' without collision
    test_storage.insert_document_and_chunks(
        tenant="tenant_alpha",
        document_id="doc-100",
        title="Alpha Policy",
        chunks=chunks_alpha,
        embedding_model="nomic-embed-text",
    )

    test_storage.insert_document_and_chunks(
        tenant="tenant_beta",
        document_id="doc-100",
        title="Beta Policy",
        chunks=chunks_beta,
        embedding_model="nomic-embed-text",
    )

    # Tenant alpha sees only their chunks
    alpha_stored = test_storage.get_chunks_for_tenant("tenant_alpha", "nomic-embed-text")
    assert len(alpha_stored) == 2
    assert all(c.tenant == "tenant_alpha" for c in alpha_stored)
    assert [c.content for c in alpha_stored] == ["Alpha text 0", "Alpha text 1"]

    # Tenant beta sees only their chunks
    beta_stored = test_storage.get_chunks_for_tenant("tenant_beta", "nomic-embed-text")
    assert len(beta_stored) == 1
    assert beta_stored[0].tenant == "tenant_beta"
    assert beta_stored[0].content == "Beta text 0"

    # A third tenant sees nothing
    assert test_storage.get_chunks_for_tenant("tenant_gamma", "nomic-embed-text") == []


def test_storage_cascade_deletion(test_storage: SQLiteStorage) -> None:
    """Deleting a document must cascade and delete all associated chunks automatically."""
    chunks = [
        ChunkRecord(position=0, content="Secured content 0", embedding=[0.1]),
        ChunkRecord(position=1, content="Secured content 1", embedding=[0.2]),
    ]

    test_storage.insert_document_and_chunks(
        tenant="tenant_alpha",
        document_id="doc-delete-test",
        title="To be deleted",
        chunks=chunks,
        embedding_model="nomic-embed-text",
    )

    assert test_storage.get_tenant_chunk_count("tenant_alpha") == 2

    # Delete the document
    deleted = test_storage.delete_document("tenant_alpha", "doc-delete-test")
    assert deleted is True

    # Chunks must be gone via ON DELETE CASCADE
    assert test_storage.get_tenant_chunk_count("tenant_alpha") == 0
    assert test_storage.get_chunks_for_tenant("tenant_alpha", "nomic-embed-text") == []
    assert test_storage.get_document("tenant_alpha", "doc-delete-test") is None


def test_storage_cross_tenant_delete_prevention(test_storage: SQLiteStorage) -> None:
    """A tenant cannot delete another tenant's document; returns False and leaves data intact."""
    chunks = [
        ChunkRecord(position=0, content="Victim content", embedding=[0.9]),
    ]

    test_storage.insert_document_and_chunks(
        tenant="victim_tenant",
        document_id="doc-target",
        title="Sensitive Victim Doc",
        chunks=chunks,
        embedding_model="nomic-embed-text",
    )

    # Attacker tries to delete victim's document
    deleted = test_storage.delete_document("attacker_tenant", "doc-target")
    assert deleted is False

    # Victim document and its chunks must be completely untouched
    victim_doc = test_storage.get_document("victim_tenant", "doc-target")
    assert victim_doc is not None
    assert victim_doc.title == "Sensitive Victim Doc"
    assert test_storage.get_tenant_chunk_count("victim_tenant") == 1


def test_storage_atomic_rollback_on_failure(test_storage: SQLiteStorage) -> None:
    """If chunk insertion fails, document and chunk writes must roll back completely."""
    # Attempt inserting chunks with duplicate positions (violates PRIMARY KEY)
    invalid_chunks = [
        ChunkRecord(position=0, content="Good chunk", embedding=[0.1]),
        ChunkRecord(position=0, content="Duplicate position chunk", embedding=[0.2]),
    ]

    with pytest.raises(sqlite3.IntegrityError):
        test_storage.insert_document_and_chunks(
            tenant="rollback_tenant",
            document_id="doc-fail",
            title="Rollback Test",
            chunks=invalid_chunks,
            embedding_model="nomic-embed-text",
        )

    # Verify atomic rollback: neither document nor chunks were committed
    assert test_storage.get_document("rollback_tenant", "doc-fail") is None
    assert test_storage.get_tenant_chunk_count("rollback_tenant") == 0


def test_storage_model_version_isolation(test_storage: SQLiteStorage) -> None:
    """Changing embedding model version isolates queries from old vectors."""
    chunks = [
        ChunkRecord(position=0, content="Model v1 chunk", embedding=[0.1, 0.2]),
    ]
    test_storage.insert_document_and_chunks(
        tenant="tenant_alpha",
        document_id="doc-model-v1",
        title="Model Versioning Doc",
        chunks=chunks,
        embedding_model="model-v1",
    )

    # Searching with matching model returns chunk
    assert len(test_storage.get_chunks_for_tenant("tenant_alpha", "model-v1")) == 1

    # Searching with updated model returns empty list
    assert test_storage.get_chunks_for_tenant("tenant_alpha", "model-v2") == []

    # But quota still accounts for stored chunks
    assert test_storage.get_tenant_chunk_count("tenant_alpha") == 1


# ---------------------------------------------------------------------------
# Ollama Client Tests (Mocked Transport)
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_ollama_client_get_embedding_success() -> None:
    """Embedding call successfully extracts vector from /api/embeddings."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/embeddings"
        return httpx.Response(200, json={"embedding": [0.123, 0.456, 0.789]})

    transport = httpx.MockTransport(handler)
    client = OllamaClient("http://127.0.0.1:11434")

    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:11434") as mock_h:

        @asynccontextmanager
        async def mock_get_client(timeout: float) -> AsyncIterator[httpx.AsyncClient]:
            yield mock_h

        client._get_client = mock_get_client  # type: ignore[assignment]
        vector = await client.get_embedding("hello world", "nomic-embed-text")
        assert vector == [0.123, 0.456, 0.789]


@pytest.mark.anyio
async def test_ollama_client_fallback_to_embed_endpoint() -> None:
    """If /api/embeddings is 404, fallback to /api/embed succeeds."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/embeddings":
            return httpx.Response(404, json={"error": "endpoint not found"})
        elif request.url.path == "/api/embed":
            return httpx.Response(200, json={"embeddings": [[0.99, 0.88]]})
        return httpx.Response(400)

    transport = httpx.MockTransport(handler)
    client = OllamaClient("http://127.0.0.1:11434")

    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:11434") as mock_h:

        @asynccontextmanager
        async def mock_get_client(timeout: float) -> AsyncIterator[httpx.AsyncClient]:
            yield mock_h

        client._get_client = mock_get_client  # type: ignore[assignment]
        vector = await client.get_embedding("fallback test", "nomic-embed-text")
        assert vector == [0.99, 0.88]


@pytest.mark.anyio
async def test_ollama_client_chat_success() -> None:
    """Chat call successfully extracts assistant response."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        return httpx.Response(
            200,
            json={
                "message": {
                    "role": "assistant",
                    "content": "Annual leave is 20 days. [S1]",
                }
            },
        )

    transport = httpx.MockTransport(handler)
    client = OllamaClient("http://127.0.0.1:11434")

    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:11434") as mock_h:

        @asynccontextmanager
        async def mock_get_client(timeout: float) -> AsyncIterator[httpx.AsyncClient]:
            yield mock_h

        client._get_client = mock_get_client  # type: ignore[assignment]
        answer = await client.chat("System prompt", "User question", "llama3.2")
        assert answer == "Annual leave is 20 days. [S1]"


@pytest.mark.anyio
async def test_ollama_client_timeout_raises_ollama_timeout_error() -> None:
    """Timeout from Ollama raises OllamaTimeoutError."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Read timed out")

    transport = httpx.MockTransport(handler)
    client = OllamaClient("http://127.0.0.1:11434")

    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:11434") as mock_h:

        @asynccontextmanager
        async def mock_get_client(timeout: float) -> AsyncIterator[httpx.AsyncClient]:
            yield mock_h

        client._get_client = mock_get_client  # type: ignore[assignment]
        with pytest.raises(OllamaTimeoutError):
            await client.get_embedding("timeout test", "nomic-embed-text")

        with pytest.raises(OllamaTimeoutError):
            await client.chat("system", "user", "llama3.2")


@pytest.mark.anyio
async def test_ollama_client_connection_error_raises_ollama_connection_error() -> None:
    """Connection failure raises OllamaConnectionError."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused")

    transport = httpx.MockTransport(handler)
    client = OllamaClient("http://127.0.0.1:11434")

    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:11434") as mock_h:

        @asynccontextmanager
        async def mock_get_client(timeout: float) -> AsyncIterator[httpx.AsyncClient]:
            yield mock_h

        client._get_client = mock_get_client  # type: ignore[assignment]
        with pytest.raises(OllamaConnectionError):
            await client.get_embedding("connect test", "nomic-embed-text")


@pytest.mark.anyio
async def test_ollama_client_server_error_and_malformed_json() -> None:
    """HTTP 500 or malformed JSON raises OllamaResponseError."""

    # HTTP 500
    def handler_500(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="Internal Server Error")

    transport_500 = httpx.MockTransport(handler_500)
    client = OllamaClient("http://127.0.0.1:11434")

    async with httpx.AsyncClient(
        transport=transport_500, base_url="http://127.0.0.1:11434"
    ) as mock_5:

        @asynccontextmanager
        async def mock_get_client_500(timeout: float) -> AsyncIterator[httpx.AsyncClient]:
            yield mock_5

        client._get_client = mock_get_client_500  # type: ignore[assignment]
        with pytest.raises(OllamaResponseError, match="status 500"):
            await client.get_embedding("500 test", "nomic-embed-text")

    # Malformed JSON
    def handler_bad_json(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="{not-valid-json}")

    transport_bad_json = httpx.MockTransport(handler_bad_json)
    async with httpx.AsyncClient(
        transport=transport_bad_json, base_url="http://127.0.0.1:11434"
    ) as mock_b:

        @asynccontextmanager
        async def mock_get_client_bad(timeout: float) -> AsyncIterator[httpx.AsyncClient]:
            yield mock_b

        client._get_client = mock_get_client_bad  # type: ignore[assignment]
        with pytest.raises(OllamaResponseError, match="invalid JSON"):
            await client.get_embedding("bad json test", "nomic-embed-text")


def test_ollama_error_is_base_exception() -> None:
    """All custom Ollama exceptions inherit from OllamaError."""
    assert issubclass(OllamaTimeoutError, OllamaError)
    assert issubclass(OllamaConnectionError, OllamaError)
    assert issubclass(OllamaResponseError, OllamaError)
