"""Vector retrieval, normalization, and exact cosine similarity ranking.

Architecture specification:
- Unit L2 vector normalization.
- Exact cosine similarity computation in Python.
- Threshold filtering (minimum similarity 0.25).
- Top-K ranking (at most 5 chunks).
"""

import math
from dataclasses import dataclass

from app.storage import StoredChunk


@dataclass(frozen=True)
class ScoredChunk:
    """Represents a retrieved chunk scored by cosine similarity."""

    chunk: StoredChunk
    score: float


def normalize_vector(vector: list[float]) -> list[float]:
    """Compute unit L2 normalized vector."""
    norm_sq = sum(x * x for x in vector)
    if norm_sq <= 0.0:
        return vector

    norm = math.sqrt(norm_sq)
    return [x / norm for x in vector]


def cosine_similarity(v1: list[float], v2: list[float]) -> float:
    """Calculate exact cosine similarity between two vectors."""
    if len(v1) != len(v2) or len(v1) == 0:
        return 0.0

    dot_product = sum(a * b for a, b in zip(v1, v2, strict=False))
    norm_a = math.sqrt(sum(a * a for a in v1))
    norm_b = math.sqrt(sum(b * b for b in v2))

    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0

    return dot_product / (norm_a * norm_b)


def rank_chunks(
    query_vector: list[float],
    candidate_chunks: list[StoredChunk],
    threshold: float = 0.25,
    top_k: int = 5,
) -> list[ScoredChunk]:
    """Rank candidate chunks by cosine similarity, filtering below similarity threshold.

    Returns at most top_k candidates with scores >= threshold in descending order.
    """
    if not candidate_chunks or not query_vector:
        return []

    norm_query = normalize_vector(query_vector)
    scored: list[ScoredChunk] = []

    for c in candidate_chunks:
        norm_chunk = normalize_vector(c.embedding)
        # Dot product of unit vectors equals cosine similarity
        score = sum(a * b for a, b in zip(norm_query, norm_chunk, strict=False))
        if score >= threshold:
            scored.append(ScoredChunk(chunk=c, score=score))

    # Sort descending by score
    scored.sort(key=lambda x: x.score, reverse=True)
    return scored[:top_k]
