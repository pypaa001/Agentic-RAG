# ── Stage 1: dependency resolver ─────────────────────────────────────────────
FROM python:3.11-slim AS builder

# Install uv and git (git is needed to fetch swarm from GitHub)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy only the lockfile/manifest first so Docker caches the install layer
COPY pyproject.toml uv.lock* ./

# Install all deps; skip building the project itself
# (indexer.py / query.py are plain scripts, not an installable package)
RUN uv sync --frozen --no-install-project --no-dev

# Copy source after deps so source edits don't bust the layer cache
COPY indexer.py query.py ./


# ── Stage 2: runtime image ────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

# Create non-root user and data directories with correct ownership
RUN useradd --create-home appuser \
    && mkdir -p /data/papers /data/faiss_index \
    && chown -R appuser:appuser /data

WORKDIR /home/appuser/app

# Copy the resolved venv and source from the builder
COPY --from=builder /app/.venv /home/appuser/app/.venv
COPY --from=builder /app/indexer.py /home/appuser/app/indexer.py
COPY --from=builder /app/query.py   /home/appuser/app/query.py

# Make venv binaries the default Python
ENV PATH="/home/appuser/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    HF_HOME="/home/appuser/.cache/huggingface" \
    TRANSFORMERS_CACHE="/home/appuser/.cache/huggingface/hub"

USER appuser

COPY agents.yaml .

CMD ["python", "-c", "print('Run indexer: python indexer.py  |  Run query: python query.py')"]