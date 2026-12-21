FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

COPY pyproject.toml uv.lock* ./
RUN uv sync --no-dev --frozen --no-install-project

ENV PATH="/app/.venv/bin:$PATH"
ENV HF_HOME=/app/models

# Pre-download FinBERT at build time so the container starts warm
RUN python -c "from transformers import pipeline; pipeline('text-classification', model='ProsusAI/finbert', device=-1)"

COPY src/ ./src/

ENV PYTHONPATH=/app/src
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

EXPOSE 8001

HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -sf http://localhost:8001/health || exit 1

# The unified server mounts /sentiment, /forecast and /anomaly. (Previously only
# the sentiment app was started, so forecasting and anomaly detection were unreachable.)
CMD ["uvicorn", "finsight.ml.server:ml_app", "--host", "0.0.0.0", "--port", "8001"]
