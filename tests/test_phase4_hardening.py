"""Phase 4 tests: Security hardening, quotas, rate limiting, and audit logging."""

import json
import logging
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import reset_settings_cache
from app.main import create_app, get_ollama_client, get_storage
from app.ollama_client import OllamaClient
from app.rate_limit import limiter
from app.storage import SQLiteStorage

SECRET_ADMIN_KEY = "demo-admin-key-super-secret-xyz-12345"
SECRET_READER_KEY = "demo-reader-key-super-secret-abc-67890"

TEST_KEYS = [
    {"key": SECRET_ADMIN_KEY, "tenant": "demo", "role": "admin"},
    {"key": SECRET_READER_KEY, "tenant": "demo", "role": "reader"},
]


class HardeningMockOllama(OllamaClient):
    """Deterministic mock for Ollama."""

    async def get_embedding(self, text: str, model: str) -> list[float]:
        return [0.5, 0.5, 0.5]

    async def chat(self, system_prompt: str, user_message: str, model: str) -> str:
        return "SECRET_MODEL_ANSWER: Leave policy is approved. [S1]"


@pytest.fixture
def hardening_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[SQLiteStorage, HardeningMockOllama]:
    reset_settings_cache()
    limiter.reset()

    db_file = tmp_path / "hardening_rag.sqlite3"
    storage = SQLiteStorage(db_file)
    mock_ollama = HardeningMockOllama()

    monkeypatch.setenv("RAG_API_KEYS_JSON", json.dumps(TEST_KEYS))
    monkeypatch.setenv("RAG_DB_PATH", str(db_file))
    monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:11434")
    monkeypatch.setenv("RAG_SIMILARITY_THRESHOLD", "0.25")
    monkeypatch.setenv("RAG_RATE_LIMIT_PER_MIN", "5")

    return storage, mock_ollama


def auth_header(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_request_body_size_limit_413(
    hardening_env: tuple[SQLiteStorage, HardeningMockOllama],
) -> None:
    """Request body exceeding 128 KiB (131,072 bytes) returns HTTP 413."""
    storage, mock_ollama = hardening_env
    app = create_app()
    app.dependency_overrides[get_storage] = lambda: storage
    app.dependency_overrides[get_ollama_client] = lambda: mock_ollama

    with TestClient(app) as client:
        # Create an oversized payload > 128 KiB
        oversized_data = "A" * (131072 + 50)
        resp = client.post(
            "/documents",
            headers=auth_header(SECRET_ADMIN_KEY),
            content=oversized_data,
        )
        assert resp.status_code == 413
        assert "128 KiB" in resp.json()["detail"]


def test_document_char_limit_422(
    hardening_env: tuple[SQLiteStorage, HardeningMockOllama],
) -> None:
    """Document text exceeding 80,000 characters returns HTTP 422."""
    storage, mock_ollama = hardening_env
    app = create_app()
    app.dependency_overrides[get_storage] = lambda: storage
    app.dependency_overrides[get_ollama_client] = lambda: mock_ollama

    with TestClient(app) as client:
        oversized_text = "A" * 80001
        resp = client.post(
            "/documents",
            headers=auth_header(SECRET_ADMIN_KEY),
            json={"title": "Too Long", "text": oversized_text},
        )
        assert resp.status_code == 422


def test_document_chunk_limit_422(
    hardening_env: tuple[SQLiteStorage, HardeningMockOllama],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Document producing more than 100 chunks returns HTTP 422."""
    storage, mock_ollama = hardening_env
    app = create_app()
    app.dependency_overrides[get_storage] = lambda: storage
    app.dependency_overrides[get_ollama_client] = lambda: mock_ollama

    # Patch chunk_text to simulate producing 101 chunks
    monkeypatch.setattr("app.main.chunk_text", lambda text: ["chunk"] * 101)

    with TestClient(app) as client:
        resp = client.post(
            "/documents",
            headers=auth_header(SECRET_ADMIN_KEY),
            json={"title": "Too Many Chunks", "text": "Valid short text"},
        )
        assert resp.status_code == 422
        assert "100 chunks" in resp.json()["detail"]


def test_tenant_chunk_quota_409(
    hardening_env: tuple[SQLiteStorage, HardeningMockOllama],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exceeding tenant quota of 10,000 chunks returns HTTP 409."""
    storage, mock_ollama = hardening_env
    app = create_app()
    app.dependency_overrides[get_storage] = lambda: storage
    app.dependency_overrides[get_ollama_client] = lambda: mock_ollama

    # Simulate tenant having 9,995 chunks already
    monkeypatch.setattr(storage, "get_tenant_chunk_count", lambda tenant: 9995)

    with TestClient(app) as client:
        # Ingest document that generates 10 chunks (total 10005 > 10000)
        # Using 8,000 chars creates ~10 chunks with 850 step
        text = "A" * 8000
        resp = client.post(
            "/documents",
            headers=auth_header(SECRET_ADMIN_KEY),
            json={"title": "Quota Exceeded", "text": text},
        )
        assert resp.status_code == 409
        assert "quota exceeded" in resp.json()["detail"]


def test_rate_limiting_429(
    hardening_env: tuple[SQLiteStorage, HardeningMockOllama],
) -> None:
    """Exceeding rate limit returns HTTP 429 with Retry-After header."""
    storage, mock_ollama = hardening_env
    app = create_app()
    app.dependency_overrides[get_storage] = lambda: storage
    app.dependency_overrides[get_ollama_client] = lambda: mock_ollama

    with TestClient(app) as client:
        # Rate limit is set to 5 per minute in fixture
        for i in range(5):
            resp = client.post(
                "/documents",
                headers=auth_header(SECRET_ADMIN_KEY),
                json={"title": f"Doc {i}", "text": "Some text content."},
            )
            assert resp.status_code == 201

        # 6th request must be rejected with 429
        resp_blocked = client.post(
            "/documents",
            headers=auth_header(SECRET_ADMIN_KEY),
            json={"title": "Blocked Doc", "text": "Some text content."},
        )
        assert resp_blocked.status_code == 429
        assert "Rate limit" in resp_blocked.json()["detail"]
        assert "Retry-After" in resp_blocked.headers


def test_defensive_security_headers(
    hardening_env: tuple[SQLiteStorage, HardeningMockOllama],
) -> None:
    """All responses must include defensive security headers."""
    storage, mock_ollama = hardening_env
    app = create_app()
    app.dependency_overrides[get_storage] = lambda: storage
    app.dependency_overrides[get_ollama_client] = lambda: mock_ollama

    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.headers.get("X-Content-Type-Options") == "nosniff"
        assert resp.headers.get("Cache-Control") == "no-store"
        assert resp.headers.get("X-Frame-Options") == "DENY"


def test_audit_logging_metadata_only_and_privacy_invariant(
    hardening_env: tuple[SQLiteStorage, HardeningMockOllama],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Structured audit logs contain metadata only: zero secrets, text, questions, or answers."""
    storage, mock_ollama = hardening_env
    app = create_app()
    app.dependency_overrides[get_storage] = lambda: storage
    app.dependency_overrides[get_ollama_client] = lambda: mock_ollama

    secret_text = "SECRET_DOCUMENT_BODY_CONFIDENTIAL_12345"
    secret_question = "SECRET_USER_QUESTION_CLASSIFIED_67890"

    with caplog.at_level(logging.INFO, logger="secure_rag.audit"):
        with TestClient(app) as client:
            # 1. Ingest
            resp_ingest = client.post(
                "/documents",
                headers=auth_header(SECRET_ADMIN_KEY),
                json={"title": "Secret Policy", "text": secret_text},
            )
            assert resp_ingest.status_code == 201
            doc_id = resp_ingest.json()["document_id"]

            # 2. Query
            resp_query = client.post(
                "/query",
                headers=auth_header(SECRET_READER_KEY),
                json={"question": secret_question},
            )
            assert resp_query.status_code == 200

            # 3. Delete
            resp_del = client.delete(
                f"/documents/{doc_id}",
                headers=auth_header(SECRET_ADMIN_KEY),
            )
            assert resp_del.status_code == 200

            # 4. Auth failure
            client.post(
                "/documents",
                headers={"Authorization": "Bearer invalid-wrong-key-secret"},
                json={"title": "Fail", "text": "Text"},
            )

    # Inspect captured logs
    audit_records = [
        r.getMessage() for r in caplog.records if r.name == "secure_rag.audit"
    ]
    assert len(audit_records) >= 4, "Expected at least 4 audit log events"

    for record_str in audit_records:
        parsed = json.loads(record_str)
        assert "timestamp" in parsed
        assert "event" in parsed

        # STRICT PRIVACY INVARIANTS:
        # None of the secret material should appear anywhere in the log string!
        assert SECRET_ADMIN_KEY not in record_str
        assert SECRET_READER_KEY not in record_str
        assert secret_text not in record_str
        assert secret_question not in record_str
        assert "SECRET_MODEL_ANSWER" not in record_str
