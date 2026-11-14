"""Phase 3 tests: Full end-to-end RAG pipeline, Section 14 smoke flow, and citations."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import reset_settings_cache
from app.grounding import ABSTENTION_MESSAGE, CITATION_FALLBACK_MESSAGE
from app.main import create_app, get_ollama_client, get_storage
from app.ollama_client import OllamaClient, OllamaTimeoutError
from app.storage import SQLiteStorage

TEST_KEYS = [
    {"key": "demo-admin-key-32-chars-minimum-x", "tenant": "demo", "role": "admin"},
    {"key": "demo-reader-key-32-chars-minimum-y", "tenant": "demo", "role": "reader"},
    {"key": "other-admin-key-32-chars-minimum-z", "tenant": "other", "role": "admin"},
]


class MockOllamaClient(OllamaClient):
    """Deterministic in-memory mock for Ollama embeddings and chat completions."""

    def __init__(self) -> None:
        super().__init__("http://127.0.0.1:11434")
        self.chat_called: bool = False
        self.chat_return_text: str | None = None
        self.fail_on_embed: bool = False

    async def get_embedding(self, text: str, model: str) -> list[float]:
        if self.fail_on_embed:
            raise OllamaTimeoutError("Simulated Ollama embedding timeout")

        # Deterministic semantic vector based on simple keyword heuristics
        lower = text.lower()
        if "leave" in lower or "annual" in lower or "approval" in lower:
            # High vector alignment for leave-related texts
            return [0.9, 0.4, 0.1]
        elif "astronomy" in lower or "galaxy" in lower:
            # Irrelevant vector
            return [0.0, 0.05, 0.95]
        else:
            return [0.1, 0.1, 0.1]

    async def chat(self, system_prompt: str, user_message: str, model: str) -> str:
        self.chat_called = True
        if self.chat_return_text is not None:
            return self.chat_return_text
        return "Employees receive 20 days of annual leave with manager approval. [S1]"


@pytest.fixture
def e2e_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[SQLiteStorage, MockOllamaClient]:
    """Set up clean SQLite storage, mock Ollama client, and environment variables."""
    reset_settings_cache()
    db_file = tmp_path / "e2e_rag.sqlite3"
    storage = SQLiteStorage(db_file)
    mock_ollama = MockOllamaClient()

    monkeypatch.setenv("RAG_API_KEYS_JSON", json.dumps(TEST_KEYS))
    monkeypatch.setenv("RAG_DB_PATH", str(db_file))
    monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:11434")
    monkeypatch.setenv("RAG_EMBED_MODEL", "nomic-embed-text")
    monkeypatch.setenv("RAG_CHAT_MODEL", "llama3.2")
    monkeypatch.setenv("RAG_SIMILARITY_THRESHOLD", "0.25")

    return storage, mock_ollama


def auth_header(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_section_14_end_to_end_smoke_flow(
    e2e_env: tuple[SQLiteStorage, MockOllamaClient],
) -> None:
    """Verify Section 14 smoke test flow: ingest -> reader query -> cross-tenant probe -> delete."""
    storage, mock_ollama = e2e_env
    app = create_app()
    app.dependency_overrides[get_storage] = lambda: storage
    app.dependency_overrides[get_ollama_client] = lambda: mock_ollama

    admin_key = TEST_KEYS[0]["key"]
    reader_key = TEST_KEYS[1]["key"]
    other_key = TEST_KEYS[2]["key"]

    with TestClient(app) as client:
        # 1. Admin ingests document
        resp_ingest = client.post(
            "/documents",
            headers=auth_header(admin_key),
            json={
                "title": "Leave policy",
                "text": "Employees get 20 days of annual leave. Manager approval is required.",
            },
        )
        assert resp_ingest.status_code == 201
        data_ingest = resp_ingest.json()
        assert "document_id" in data_ingest
        assert data_ingest["chunk_count"] == 1
        doc_id = data_ingest["document_id"]

        # 2. Reader queries knowledge base -> gets grounded answer with [S1] source
        resp_query = client.post(
            "/query",
            headers=auth_header(reader_key),
            json={"question": "How much annual leave is available?"},
        )
        assert resp_query.status_code == 200
        data_query = resp_query.json()
        assert "20 days" in data_query["answer"]
        assert len(data_query["sources"]) == 1
        assert data_query["sources"][0]["label"] == "S1"
        assert data_query["sources"][0]["document_id"] == doc_id
        assert data_query["sources"][0]["title"] == "Leave policy"

        # 3. Other tenant queries same question -> gets zero sources and abstention
        resp_other = client.post(
            "/query",
            headers=auth_header(other_key),
            json={"question": "How much annual leave is available?"},
        )
        assert resp_other.status_code == 200
        data_other = resp_other.json()
        assert data_other["sources"] == []
        assert data_other["answer"] == ABSTENTION_MESSAGE

        # 4. Cross-tenant delete attempt returns 404 (not 403 or 200)
        resp_bad_del = client.delete(
            f"/documents/{doc_id}",
            headers=auth_header(other_key),
        )
        assert resp_bad_del.status_code == 404

        # 5. Admin deletes document
        resp_del = client.delete(
            f"/documents/{doc_id}",
            headers=auth_header(admin_key),
        )
        assert resp_del.status_code == 200
        assert resp_del.json() == {"deleted": True}

        # 6. Re-query after deletion -> abstains with empty sources
        resp_requery = client.post(
            "/query",
            headers=auth_header(reader_key),
            json={"question": "How much annual leave is available?"},
        )
        assert resp_requery.status_code == 200
        assert resp_requery.json()["sources"] == []
        assert resp_requery.json()["answer"] == ABSTENTION_MESSAGE


def test_abstention_without_chat_call(
    e2e_env: tuple[SQLiteStorage, MockOllamaClient],
) -> None:
    """When no retrieved chunks exceed similarity threshold, abstain WITHOUT calling chat."""
    storage, mock_ollama = e2e_env
    app = create_app()
    app.dependency_overrides[get_storage] = lambda: storage
    app.dependency_overrides[get_ollama_client] = lambda: mock_ollama

    admin_key = TEST_KEYS[0]["key"]
    reader_key = TEST_KEYS[1]["key"]

    with TestClient(app) as client:
        # Ingest leave policy
        client.post(
            "/documents",
            headers=auth_header(admin_key),
            json={"title": "Leave policy", "text": "Annual leave details..."},
        )

        # Ask totally unrelated question (astronomy)
        mock_ollama.chat_called = False
        resp = client.post(
            "/query",
            headers=auth_header(reader_key),
            json={"question": "What is the speed of light in deep astronomy?"},
        )
        assert resp.status_code == 200
        assert resp.json()["answer"] == ABSTENTION_MESSAGE
        assert resp.json()["sources"] == []
        # Verify Ollama chat was NEVER called!
        assert mock_ollama.chat_called is False


def test_out_of_range_citation_fallback(
    e2e_env: tuple[SQLiteStorage, MockOllamaClient],
) -> None:
    """If the LLM invents an out-of-range citation [S99], safe fallback message is returned."""
    storage, mock_ollama = e2e_env
    # Instruct mock to return an invalid hallucinated citation index
    mock_ollama.chat_return_text = "Here is an answer citing [S1] and also invented [S99]."

    app = create_app()
    app.dependency_overrides[get_storage] = lambda: storage
    app.dependency_overrides[get_ollama_client] = lambda: mock_ollama

    admin_key = TEST_KEYS[0]["key"]
    reader_key = TEST_KEYS[1]["key"]

    with TestClient(app) as client:
        client.post(
            "/documents",
            headers=auth_header(admin_key),
            json={"title": "Leave policy", "text": "Leave rules and approval."},
        )

        resp = client.post(
            "/query",
            headers=auth_header(reader_key),
            json={"question": "What is the leave policy?"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["answer"] == CITATION_FALLBACK_MESSAGE
        # Sources are still provided for auditability
        assert len(data["sources"]) == 1


def test_ollama_failure_during_ingest_rollback(
    e2e_env: tuple[SQLiteStorage, MockOllamaClient],
) -> None:
    """If Ollama embedding fails during ingestion, return 503 and commit zero rows."""
    storage, mock_ollama = e2e_env
    mock_ollama.fail_on_embed = True

    app = create_app()
    app.dependency_overrides[get_storage] = lambda: storage
    app.dependency_overrides[get_ollama_client] = lambda: mock_ollama

    admin_key = TEST_KEYS[0]["key"]

    with TestClient(app) as client:
        resp = client.post(
            "/documents",
            headers=auth_header(admin_key),
            json={"title": "Failed Doc", "text": "Some text to embed."},
        )
        assert resp.status_code == 503
        assert "Model service error" in resp.json()["detail"]

    # Storage must have ZERO rows
    assert storage.get_tenant_chunk_count("demo") == 0
