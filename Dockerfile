FROM python:3.11-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/

ENV UV_LINK_MODE=copy HF_HOME=/opt/hf_cache
WORKDIR /app

# CPU-only dependencies (torch is pinned to the CPU index in pyproject.toml)
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --no-cache

# Cache both models the app loads at startup, so the first run needs no downloads
RUN /app/.venv/bin/python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('BAAI/bge-reranker-base')"


FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 HF_HOME=/opt/hf_cache PATH="/app/.venv/bin:$PATH"
WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /opt/hf_cache /opt/hf_cache
COPY app/ ./app/
COPY static/ ./static/
COPY corpus/ ./corpus/
COPY eval/ ./eval/

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health', timeout=4)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
