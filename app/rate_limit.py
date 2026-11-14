"""In-memory sliding-window rate limiter.

Architecture specification:
- Per-key sliding window tracking.
- Defaults to 60 requests per minute (configurable via RAG_RATE_LIMIT_PER_MIN).
- Returns HTTP 429 Too Many Requests when quota is exceeded.
- Single-process MVP control; in production this should use a centralized Redis store.
"""

import threading
import time
from collections import defaultdict

from fastapi import Depends, HTTPException, status

from app.auth import CallerIdentity, get_current_identity
from app.config import Settings, get_settings


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter."""

    def __init__(self, window_seconds: float = 60.0) -> None:
        self.window_seconds = window_seconds
        self._history: dict[str, list[float]] = defaultdict(list)
        self._lock = threading.Lock()

    def check(self, key_id: str, max_requests: int) -> tuple[bool, int]:
        """Check if request is allowed within current sliding window.

        Returns (is_allowed, retry_after_seconds).
        """
        now = time.time()
        cutoff = now - self.window_seconds

        with self._lock:
            timestamps = self._history[key_id]
            # Prune entries older than window
            valid_timestamps = [t for t in timestamps if t > cutoff]
            self._history[key_id] = valid_timestamps

            if len(valid_timestamps) >= max_requests:
                earliest = valid_timestamps[0]
                retry_after = max(1, int(earliest + self.window_seconds - now))
                return False, retry_after

            valid_timestamps.append(now)
            return True, 0

    def reset(self) -> None:
        """Clear all rate limiting state (primarily for test isolation)."""
        with self._lock:
            self._history.clear()


# Module-level singleton instance
limiter = SlidingWindowRateLimiter(window_seconds=60.0)


def enforce_rate_limit(
    identity: CallerIdentity = Depends(get_current_identity),
    settings: Settings = Depends(get_settings),
) -> None:
    """FastAPI dependency enforcing per-key sliding-window rate limits."""
    allowed, retry_after = limiter.check(
        key_id=identity.key_preview,
        max_requests=settings.rag_rate_limit_per_min,
    )
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit of {settings.rag_rate_limit_per_min} requests per minute exceeded.",
            headers={"Retry-After": str(retry_after)},
        )
