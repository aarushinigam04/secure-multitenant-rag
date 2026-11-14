"""Tenant-scoped SQLite storage layer with composite keys and cascade deletion.

Architecture rules enforced:
1. Every connection enables PRAGMA foreign_keys = ON.
2. Documents table uses PRIMARY KEY (tenant, id).
3. Chunks table uses PRIMARY KEY (tenant, document_id, position) and
   FOREIGN KEY (tenant, document_id) REFERENCES documents(tenant, id) ON DELETE CASCADE.
4. Parameterized queries with explicit `tenant = ?` on every operation.
5. Atomic transaction commits document + chunks together or rolls back completely.
"""

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ChunkRecord:
    """Represents a chunk and its embedding to be stored."""

    position: int
    content: str
    embedding: list[float]


@dataclass(frozen=True)
class StoredChunk:
    """Represents a retrieved chunk with parent document metadata."""

    tenant: str
    document_id: str
    title: str
    position: int
    content: str
    embedding: list[float]
    embedding_model: str


@dataclass(frozen=True)
class DocumentRecord:
    """Represents a document header record."""

    tenant: str
    id: str
    title: str
    created_at: float


class SQLiteStorage:
    """Thread-safe SQLite storage manager with tenant-scoped isolation."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def _get_connection(self) -> sqlite3.Connection:
        """Create a new SQLite connection with foreign keys enabled."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def init_db(self) -> None:
        """Initialize database schema with composite primary and foreign keys."""
        with self._get_connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    tenant TEXT NOT NULL,
                    id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    PRIMARY KEY (tenant, id)
                );
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS chunks (
                    tenant TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    position INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    embedding TEXT NOT NULL,
                    embedding_model TEXT NOT NULL,
                    PRIMARY KEY (tenant, document_id, position),
                    FOREIGN KEY (tenant, document_id)
                        REFERENCES documents(tenant, id) ON DELETE CASCADE
                );
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_chunks_tenant_model
                ON chunks (tenant, embedding_model);
            """)
            conn.commit()

    def insert_document_and_chunks(
        self,
        tenant: str,
        document_id: str,
        title: str,
        chunks: list[ChunkRecord],
        embedding_model: str,
    ) -> None:
        """Atomically insert document metadata and all corresponding chunks.

        If any error occurs, the transaction rolls back leaving zero partial rows.
        """
        now = time.time()
        conn = self._get_connection()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO documents (tenant, id, title, created_at)
                    VALUES (?, ?, ?, ?);
                    """,
                    (tenant, document_id, title, now),
                )
                chunk_rows = [
                    (
                        tenant,
                        document_id,
                        chunk.position,
                        chunk.content,
                        json.dumps(chunk.embedding),
                        embedding_model,
                    )
                    for chunk in chunks
                ]
                conn.executemany(
                    """
                    INSERT INTO chunks (
                        tenant, document_id, position, content, embedding, embedding_model
                    )
                    VALUES (?, ?, ?, ?, ?, ?);
                    """,
                    chunk_rows,
                )
        finally:
            conn.close()

    def get_chunks_for_tenant(self, tenant: str, embedding_model: str) -> list[StoredChunk]:
        """Fetch all chunks belonging to a tenant matching the active embedding model."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                SELECT
                    c.tenant, c.document_id, d.title, c.position,
                    c.content, c.embedding, c.embedding_model
                FROM chunks c
                JOIN documents d ON c.tenant = d.tenant AND c.document_id = d.id
                WHERE c.tenant = ? AND c.embedding_model = ?
                ORDER BY c.document_id, c.position;
                """,
                (tenant, embedding_model),
            )
            rows = cursor.fetchall()

        results: list[StoredChunk] = []
        for r in rows:
            results.append(
                StoredChunk(
                    tenant=r["tenant"],
                    document_id=r["document_id"],
                    title=r["title"],
                    position=r["position"],
                    content=r["content"],
                    embedding=json.loads(r["embedding"]),
                    embedding_model=r["embedding_model"],
                )
            )
        return results

    def delete_document(self, tenant: str, document_id: str) -> bool:
        """Delete a document within caller's tenant; child chunks cascade delete.

        Returns True if a document was deleted, False if not found or belongs to another tenant.
        """
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                DELETE FROM documents
                WHERE tenant = ? AND id = ?;
                """,
                (tenant, document_id),
            )
            conn.commit()
            return cursor.rowcount > 0

    def get_tenant_chunk_count(self, tenant: str) -> int:
        """Return the total number of chunks currently stored for a tenant."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                SELECT COUNT(*) FROM chunks
                WHERE tenant = ?;
                """,
                (tenant,),
            )
            row = cursor.fetchone()
            return int(row[0]) if row else 0

    def get_document(self, tenant: str, document_id: str) -> DocumentRecord | None:
        """Retrieve document header if it exists within caller's tenant."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                SELECT tenant, id, title, created_at
                FROM documents
                WHERE tenant = ? AND id = ?;
                """,
                (tenant, document_id),
            )
            row = cursor.fetchone()
            if not row:
                return None
            return DocumentRecord(
                tenant=row["tenant"],
                id=row["id"],
                title=row["title"],
                created_at=row["created_at"],
            )

    def get_document_chunks(self, tenant: str, document_id: str) -> list[StoredChunk]:
        """Retrieve all chunks belonging to a specific document within a tenant."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                SELECT
                    c.tenant, c.document_id, d.title, c.position,
                    c.content, c.embedding, c.embedding_model
                FROM chunks c
                JOIN documents d ON c.tenant = d.tenant AND c.document_id = d.id
                WHERE c.tenant = ? AND c.document_id = ?
                ORDER BY c.position;
                """,
                (tenant, document_id),
            )
            rows = cursor.fetchall()

        return [
            StoredChunk(
                tenant=r["tenant"],
                document_id=r["document_id"],
                title=r["title"],
                position=r["position"],
                content=r["content"],
                embedding=json.loads(r["embedding"]),
                embedding_model=r["embedding_model"],
            )
            for r in rows
        ]
