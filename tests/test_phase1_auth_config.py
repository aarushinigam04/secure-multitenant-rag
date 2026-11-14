"""Phase 1 tests: Configuration validation, constant-time RBAC, and schemas."""

import json

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.auth import CallerIdentity, require_admin, require_reader_or_admin
from app.config import Settings, reset_settings_cache
from app.main import create_app
from app.schemas import IngestRequest, QueryRequest

TEST_KEYS = [
    {"key": "test-admin-secret-key-32-chars-long", "tenant": "alpha", "role": "admin"},
    {"key": "test-reader-secret-key-32-chars-long", "tenant": "alpha", "role": "reader"},
    {"key": "other-admin-secret-key-32-chars-long", "tenant": "beta", "role": "admin"},
]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure clean environment with valid test configuration for each test."""
    reset_settings_cache()
    monkeypatch.setenv("RAG_API_KEYS_JSON", json.dumps(TEST_KEYS))
    monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:11434")
    monkeypatch.setenv("RAG_DB_PATH", "./rag-data/test.sqlite3")
    monkeypatch.setenv("RAG_EMBED_MODEL", "nomic-embed-text")
    monkeypatch.setenv("RAG_CHAT_MODEL", "llama3.2")
    monkeypatch.setenv("RAG_SIMILARITY_THRESHOLD", "0.25")
    monkeypatch.setenv("RAG_RATE_LIMIT_PER_MIN", "60")


def test_health_public() -> None:
    """GET /health must return 200 without requiring authentication."""
    app = create_app()
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


def test_ollama_url_validation_loopback_accepted() -> None:
    """Loopback URLs must pass startup validation."""
    valid_loopbacks = [
        "http://127.0.0.1:11434",
        "http://localhost:11434",
        "http://[::1]:11434",
        "https://external-host.example.com",
        "https://ollama.internal.net:8443",
    ]
    for url in valid_loopbacks:
        env = {
            "RAG_API_KEYS_JSON": json.dumps(TEST_KEYS),
            "OLLAMA_URL": url,
        }
        settings = Settings.load_from_env(env)
        assert settings.ollama_url == url


def test_ollama_url_validation_non_loopback_http_rejected() -> None:
    """Non-loopback http:// URLs must be rejected with ValueError at startup."""
    invalid_urls = [
        "http://remote-server.com:11434",
        "http://192.168.1.100:11434",
        "http://ollama-service:11434",
        "ftp://127.0.0.1:11434",
    ]
    for url in invalid_urls:
        env = {
            "RAG_API_KEYS_JSON": json.dumps(TEST_KEYS),
            "OLLAMA_URL": url,
        }
        with pytest.raises(ValueError, match="rejected|Invalid OLLAMA_URL scheme"):
            Settings.load_from_env(env)


def test_api_keys_validation_errors() -> None:
    """RAG_API_KEYS_JSON must enforce non-empty array and valid roles."""
    # Missing key env var
    with pytest.raises(ValueError, match="required"):
        Settings.load_from_env({})

    # Malformed JSON
    with pytest.raises(ValueError, match="not valid JSON"):
        Settings.load_from_env({"RAG_API_KEYS_JSON": "{invalid-json"})

    # Empty list
    with pytest.raises(ValueError, match="non-empty JSON array"):
        Settings.load_from_env({"RAG_API_KEYS_JSON": "[]"})

    # Invalid role
    with pytest.raises(ValidationError):
        Settings.load_from_env(
            {
                "RAG_API_KEYS_JSON": json.dumps(
                    [
                        {
                            "key": "test-key-32-chars-long-example",
                            "tenant": "t1",
                            "role": "superadmin",
                        }
                    ]
                )
            }
        )


def test_auth_rbac_dependencies() -> None:
    """Test RBAC dependencies on protected test routes."""
    test_app = FastAPI()

    @test_app.get("/test/admin")
    def admin_endpoint(identity: CallerIdentity = Depends(require_admin)) -> dict[str, str]:
        return {"tenant": identity.tenant, "role": identity.role.value}

    @test_app.get("/test/query")
    def query_endpoint(
        identity: CallerIdentity = Depends(require_reader_or_admin),
    ) -> dict[str, str]:
        return {"tenant": identity.tenant, "role": identity.role.value}

    client = TestClient(test_app)

    # 1. Missing Authorization header -> 401
    resp = client.get("/test/admin")
    assert resp.status_code == 401
    assert "WWW-Authenticate" in resp.headers

    # 2. Malformed header (not Bearer) -> 401
    resp = client.get("/test/admin", headers={"Authorization": "Basic dXNlcjpwYXNz"})
    assert resp.status_code == 401

    # 3. Invalid Bearer token -> 401
    resp = client.get("/test/admin", headers={"Authorization": "Bearer wrong-key"})
    assert resp.status_code == 401

    # 4. Reader access to admin endpoint -> 403 Forbidden
    reader_key = TEST_KEYS[1]["key"]
    resp = client.get("/test/admin", headers={"Authorization": f"Bearer {reader_key}"})
    assert resp.status_code == 403
    assert "admin role required" in resp.json()["detail"]

    # 5. Admin access to admin endpoint -> 200 OK
    admin_key = TEST_KEYS[0]["key"]
    resp = client.get("/test/admin", headers={"Authorization": f"Bearer {admin_key}"})
    assert resp.status_code == 200
    assert resp.json() == {"tenant": "alpha", "role": "admin"}

    # 6. Reader access to query endpoint -> 200 OK
    resp = client.get("/test/query", headers={"Authorization": f"Bearer {reader_key}"})
    assert resp.status_code == 200
    assert resp.json() == {"tenant": "alpha", "role": "reader"}

    # 7. Admin access to query endpoint -> 200 OK
    resp = client.get("/test/query", headers={"Authorization": f"Bearer {admin_key}"})
    assert resp.status_code == 200
    assert resp.json() == {"tenant": "alpha", "role": "admin"}


def test_schema_extra_forbid() -> None:
    """Schemas must reject injected fields (such as 'tenant') with 422."""
    # IngestRequest with injected tenant
    with pytest.raises(ValidationError):
        IngestRequest.model_validate(
            {
                "title": "Document Title",
                "text": "Valid text body",
                "tenant": "injected-tenant-id",
            }
        )

    # QueryRequest with injected tenant
    with pytest.raises(ValidationError):
        QueryRequest.model_validate(
            {
                "question": "What is the policy?",
                "tenant": "injected-tenant-id",
            }
        )

    # Valid instances validate successfully
    valid_ingest = IngestRequest.model_validate(
        {
            "title": "Document Title",
            "text": "Valid text body",
        }
    )
    assert valid_ingest.title == "Document Title"

    valid_query = QueryRequest.model_validate({"question": "What is the policy?"})
    assert valid_query.question == "What is the policy?"
