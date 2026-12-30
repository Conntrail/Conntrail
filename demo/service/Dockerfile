# Conntrail live demo service (BYOK).
# Build from the repo root:
#   docker build -f demo/service/Dockerfile -t conntrail-live-demo .

FROM ghcr.io/astral-sh/uv:latest AS uvbin

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    PYTHONPATH=/app/src

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uvbin /uv /usr/local/bin/uv

COPY pyproject.toml ./
COPY src ./src
COPY demo ./demo

RUN uv venv /opt/venv \
    && uv pip install --python /opt/venv/bin/python ".[server,openai,groq,anthropic,google]" \
    && useradd --create-home --uid 1000 conntrail

ENV PATH="/opt/venv/bin:$PATH"
USER conntrail

EXPOSE 8000

CMD ["uvicorn", "demo.service.app:app", "--host", "0.0.0.0", "--port", "8000"]
