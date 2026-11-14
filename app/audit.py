"""Structured JSON metadata-only audit logger.

Strict privacy invariants:
- NEVER logs API keys or authorization tokens.
- NEVER logs document content, text, or titles.
- NEVER logs user questions or prompt text.
- NEVER logs generated model answers or intermediate contexts.
- Only metadata (tenants, document IDs, chunk counts, source counts, latencies, failure types).
"""

import json
import logging
import time

audit_logger = logging.getLogger("secure_rag.audit")
if not audit_logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter("%(message)s")
    handler.setFormatter(formatter)
    audit_logger.addHandler(handler)
    audit_logger.setLevel(logging.INFO)


def _emit(event_data: dict[str, object]) -> None:
    """Serialize metadata-only event dict to JSON and emit to audit logger."""
    payload = {"timestamp": time.time(), **event_data}
    audit_logger.info(json.dumps(payload))


def log_ingest(
    tenant: str,
    document_id: str,
    chunk_count: int,
    duration_ms: float,
) -> None:
    """Log document ingestion audit event (metadata only)."""
    _emit(
        {
            "event": "ingest",
            "tenant": tenant,
            "document_id": document_id,
            "chunk_count": chunk_count,
            "duration_ms": round(duration_ms, 2),
        }
    )


def log_delete(
    tenant: str,
    document_id: str,
    duration_ms: float,
) -> None:
    """Log document deletion audit event (metadata only)."""
    _emit(
        {
            "event": "delete",
            "tenant": tenant,
            "document_id": document_id,
            "duration_ms": round(duration_ms, 2),
        }
    )


def log_query(
    tenant: str,
    source_count: int,
    duration_ms: float,
) -> None:
    """Log question-answering query audit event (metadata only)."""
    _emit(
        {
            "event": "query",
            "tenant": tenant,
            "source_count": source_count,
            "duration_ms": round(duration_ms, 2),
        }
    )


def log_auth_failure(reason: str, client_ip: str | None = None) -> None:
    """Log authentication or authorization failure audit event (metadata only)."""
    _emit(
        {
            "event": "auth_failure",
            "reason": reason,
            "client_ip": client_ip or "unknown",
        }
    )


def log_model_failure(tenant: str, model: str, error_type: str) -> None:
    """Log Ollama model service failure audit event (metadata only)."""
    _emit(
        {
            "event": "model_failure",
            "tenant": tenant,
            "model": model,
            "error_type": error_type,
        }
    )
