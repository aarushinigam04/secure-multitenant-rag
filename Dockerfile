# ==============================================================================
# Dockerfile: Secure Multi-Tenant RAG Assistant
# Containerized reference implementation with non-root security boundaries
# ==============================================================================

FROM python:3.11-slim as runtime

# Prevent Python from writing .pyc files and enable unbuffered logging
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    RAG_DB_PATH="/app/rag-data/rag.sqlite3" \
    PORT=8000

# Install security updates and ca-certificates
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Create dedicated non-root user and group
RUN groupadd -g 10001 appgroup && \
    useradd -u 10001 -g appgroup -s /sbin/nologin -d /app appuser

WORKDIR /app

# Copy dependency specifications first to leverage build cache
COPY pyproject.toml README.md ./

# Install production dependencies only
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir .

# Copy application source code and entrypoint
COPY app/ ./app/
COPY secure_rag.py ./

# Create data directory for SQLite database with proper ownership
RUN mkdir -p /app/rag-data && \
    chown -R appuser:appgroup /app

# Switch to unprivileged non-root user
USER appuser

# Expose HTTP API port
EXPOSE 8000

# Container liveness probe against unauthenticated /health endpoint
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

# Launch production server without access log (logs handled via structured audit)
CMD ["python", "-m", "uvicorn", "secure_rag:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
