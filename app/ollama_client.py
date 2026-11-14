"""Ollama HTTP client with timeouts, payload validation, and clean error handling.

All connection failures, timeouts, and malformed model responses raise subclasses of
OllamaError, which map to HTTP 503 Service Unavailable at the API layer.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from pydantic import BaseModel, ConfigDict


class OllamaError(Exception):
    """Base exception for all Ollama model service errors."""


class OllamaConnectionError(OllamaError):
    """Connection failed, refused, or network unreachable."""


class OllamaTimeoutError(OllamaError):
    """Request timed out waiting for Ollama model inference."""


class OllamaResponseError(OllamaError):
    """Ollama service returned an error status code or malformed JSON."""


class ChatMessage(BaseModel):
    """Message structure for Ollama chat API."""

    model_config = ConfigDict(extra="ignore")
    role: str
    content: str


class OllamaClient:
    """Async HTTP client for local Ollama embedding and generation endpoints."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        embed_timeout: float = 30.0,
        chat_timeout: float = 90.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.embed_timeout = embed_timeout
        self.chat_timeout = chat_timeout

    @asynccontextmanager
    async def _get_client(self, timeout: float) -> AsyncIterator[httpx.AsyncClient]:
        """Context manager creating an AsyncClient with proper timeout and trust_env."""
        async with httpx.AsyncClient(
            base_url=self.base_url,
            timeout=timeout,
            trust_env=False,
        ) as client:
            yield client

    async def get_embedding(self, text: str, model: str) -> list[float]:
        """Generate vector embedding for a single text chunk.

        Calls Ollama's /api/embeddings endpoint (with fallback to /api/embed).
        """
        try:
            async with self._get_client(timeout=self.embed_timeout) as client:
                response = await client.post(
                    "/api/embeddings",
                    json={"model": model, "prompt": text},
                )

                # Fallback to newer /api/embed endpoint if /api/embeddings is 404
                if response.status_code == 404:
                    response = await client.post(
                        "/api/embed",
                        json={"model": model, "input": text},
                    )

        except httpx.TimeoutException as exc:
            msg = f"Embedding request timed out after {self.embed_timeout}s: {exc}"
            raise OllamaTimeoutError(msg) from exc
        except (httpx.ConnectError, httpx.NetworkError) as exc:
            msg = f"Failed to connect to Ollama at {self.base_url}: {exc}"
            raise OllamaConnectionError(msg) from exc
        except httpx.HTTPError as exc:
            raise OllamaResponseError(f"HTTP error connecting to Ollama: {exc}") from exc

        if response.status_code != 200:
            raise OllamaResponseError(
                f"Ollama embedding failed with status {response.status_code}: {response.text[:200]}"
            )

        try:
            data = response.json()
        except Exception as exc:
            raise OllamaResponseError(f"Ollama returned invalid JSON: {exc}") from exc

        embedding: list[float] | None = None
        if "embedding" in data and isinstance(data["embedding"], list):
            embedding = data["embedding"]
        elif (
            "embeddings" in data
            and isinstance(data["embeddings"], list)
            and len(data["embeddings"]) > 0
            and isinstance(data["embeddings"][0], list)
        ):
            embedding = data["embeddings"][0]

        if embedding is None or len(embedding) == 0:
            raise OllamaResponseError("Ollama response missing valid vector embedding.")

        return [float(x) for x in embedding]

    async def chat(
        self,
        system_prompt: str,
        user_message: str,
        model: str,
    ) -> str:
        """Call Ollama chat completion API with untrusted context and system instructions."""
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            "stream": False,
        }

        try:
            async with self._get_client(timeout=self.chat_timeout) as client:
                response = await client.post("/api/chat", json=payload)
        except httpx.TimeoutException as exc:
            msg = f"Chat request timed out after {self.chat_timeout}s: {exc}"
            raise OllamaTimeoutError(msg) from exc
        except (httpx.ConnectError, httpx.NetworkError) as exc:
            msg = f"Failed to connect to Ollama at {self.base_url}: {exc}"
            raise OllamaConnectionError(msg) from exc
        except httpx.HTTPError as exc:
            raise OllamaResponseError(f"HTTP error communicating with Ollama: {exc}") from exc

        if response.status_code != 200:
            raise OllamaResponseError(
                f"Ollama chat failed with status {response.status_code}: {response.text[:200]}"
            )

        try:
            data = response.json()
        except Exception as exc:
            raise OllamaResponseError(f"Ollama chat returned invalid JSON: {exc}") from exc

        try:
            content = data["message"]["content"]
            if not isinstance(content, str):
                raise ValueError("Message content is not a string")
            return content
        except (KeyError, TypeError, ValueError) as exc:
            msg = f"Ollama chat response missing expected message content: {exc}"
            raise OllamaResponseError(msg) from exc
