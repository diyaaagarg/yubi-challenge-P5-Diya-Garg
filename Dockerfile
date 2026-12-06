# Reproducible Python 3.11 slim image (exact patch tag pinned)
FROM python:3.11.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install pinned dependencies with cryptographic hash verification
COPY requirements.lock /app/requirements.lock
RUN pip install --no-cache-dir --require-hashes -r /app/requirements.lock

# Copy application source, sample out-of-sample data, and configuration
COPY pyproject.toml /app/pyproject.toml
COPY config.yaml /app/config.yaml
COPY data/ /app/data/
COPY src/ /app/src/

# Install the local package without re-resolving pinned dependencies
RUN pip install --no-cache-dir --no-deps --no-build-isolation .

# Create non-root user and writable output directory
RUN useradd --create-home --uid 10001 --shell /sbin/nologin appuser \
    && mkdir -p /app/out \
    && chown -R appuser:appuser /app

USER appuser

CMD ["python", "-m", "portfolio_ms", "run", "--config", "/app/config.yaml", "--out", "/app/out"]
