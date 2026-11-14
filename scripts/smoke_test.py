"""End-to-End Smoke Test matching Section 14 of the implementation guide.

Workflow:
1. Admin ingests a leave policy document under tenant 'demo'.
2. Reader from tenant 'demo' queries the knowledge base and verifies grounded answer + sources.
3. Admin from tenant 'other' queries the exact same question and verifies zero sources returned.
4. Admin deletes the document under tenant 'demo'.
5. Re-query verifies data is cleanly removed and abstains.
"""

import json
import os
import sys

import httpx


def run_smoke_test(base_url: str = "http://127.0.0.1:8000") -> None:
    """Execute Section 14 smoke test against live or test server."""
    raw_keys = os.environ.get("RAG_API_KEYS_JSON")
    if not raw_keys:
        print("Error: RAG_API_KEYS_JSON environment variable is not set.", file=sys.stderr)
        sys.exit(1)

    keys = json.loads(raw_keys)
    if len(keys) < 3:
        msg = "Error: RAG_API_KEYS_JSON must have at least 3 keys (admin, reader, other)."
        print(msg, file=sys.stderr)
        sys.exit(1)

    admin, reader, other = [x["key"] for x in keys[:3]]

    def auth(k: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {k}"}

    print(f"Connecting to Secure RAG API at {base_url}...")
    with httpx.Client(base_url=base_url, timeout=180.0, trust_env=False) as client:
        # Step 1: Health check
        r_health = client.get("/health")
        r_health.raise_for_status()
        print(f"[1/5] Health check: {r_health.json()}")

        # Step 2: Admin ingests document
        print("[2/5] Ingesting policy document as tenant demo admin...")
        r_ingest = client.post(
            "/documents",
            headers=auth(admin),
            json={
                "title": "Leave policy",
                "text": "Employees get 20 days of annual leave. Manager approval is required.",
            },
        )
        r_ingest.raise_for_status()
        doc_data = r_ingest.json()
        doc_id = doc_data["document_id"]
        print(f"      Ingested document_id={doc_id}, chunk_count={doc_data['chunk_count']}")

        # Step 3: Reader queries knowledge base
        print("[3/5] Querying knowledge base as tenant demo reader...")
        r_query_reader = client.post(
            "/query",
            headers=auth(reader),
            json={"question": "How much annual leave is available?"},
        )
        r_query_reader.raise_for_status()
        reader_resp = r_query_reader.json()
        print(f"      Tenant reader answer: {reader_resp['answer']}")
        print(f"      Tenant reader sources: {reader_resp['sources']}")
        assert len(reader_resp["sources"]) > 0, "Expected at least 1 source citation for reader"

        # Step 4: Other tenant queries knowledge base (Isolation check)
        print("[4/5] Probing knowledge base as tenant other admin (isolation check)...")
        r_query_other = client.post(
            "/query",
            headers=auth(other),
            json={"question": "How much annual leave is available?"},
        )
        r_query_other.raise_for_status()
        other_resp = r_query_other.json()
        print(f"      Other tenant answer: {other_resp['answer']}")
        print(f"      Other tenant sources: {other_resp['sources']}")
        assert other_resp["sources"] == [], "SECURITY VIOLATION: Cross-tenant sources returned!"
        print("      PASS: Zero sources leaked across tenant boundary.")

        # Step 5: Admin deletes document
        print(f"[5/5] Deleting document {doc_id} as tenant demo admin...")
        r_del = client.delete(f"/documents/{doc_id}", headers=auth(admin))
        r_del.raise_for_status()
        print(f"      Delete response: {r_del.json()}")

        # Verification: Re-query after deletion
        r_requery = client.post(
            "/query",
            headers=auth(reader),
            json={"question": "How much annual leave is available?"},
        )
        r_requery.raise_for_status()
        assert r_requery.json()["sources"] == [], "Expected zero sources after document deletion"
        print("      PASS: Document successfully cascaded and removed.")

    print("\nSmoke test completed successfully: 100% PASS.")


if __name__ == "__main__":
    target_url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
    run_smoke_test(target_url)
