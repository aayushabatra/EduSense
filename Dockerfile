# API server image. The webcam agent runs on the student's machine, not in Docker,
# so OpenCV is not installed here and the image stays small.
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install dependencies first so code changes don't invalidate this layer.
COPY pyproject.toml README.md ./
COPY src/edusense/__init__.py src/edusense/__init__.py
RUN pip install ".[api,postgres]"

COPY src ./src
RUN pip install --no-deps .

# Run as a non-root user. It owns /app/data, where the default SQLite database lives
# when no PostgreSQL URL is given (docker-compose sets one).
RUN useradd --create-home --uid 1000 edusense \
 && mkdir -p /app/data && chown edusense:edusense /app/data
USER edusense
ENV EDUSENSE_DATABASE_URL=sqlite:////app/data/edusense.db
VOLUME ["/app/data"]

EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "edusense.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
