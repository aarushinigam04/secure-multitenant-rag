"""Top-level entrypoint for Uvicorn runner compatibility.

Allows starting the server with:
python -m uvicorn secure_rag:app --host 127.0.0.1 --port 8000 --no-access-log
"""

from app.main import app

__all__ = ["app"]
