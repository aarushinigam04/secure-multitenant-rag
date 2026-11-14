"""Deterministic character-based text chunking.

Architecture specification:
- Chunk size: 1,000 characters
- Chunk overlap: 150 characters
- Deterministic sliding-window progression
"""


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[str]:
    """Split input text into deterministic overlapping character chunks.

    Args:
        text: Plaintext document content to split.
        chunk_size: Maximum character length per chunk (default 1000).
        overlap: Character overlap between contiguous chunks (default 150).

    Returns:
        List of text chunks. Returns empty list if text is empty.
    """
    if not text:
        return []

    if len(text) <= chunk_size:
        return [text]

    step = chunk_size - overlap
    if step <= 0:
        raise ValueError("chunk_size must be strictly greater than overlap.")

    chunks: list[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunks.append(text[start:end])
        if end >= text_len:
            break
        start += step

    return chunks
