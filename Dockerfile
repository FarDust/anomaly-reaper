FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_HTTP_TIMEOUT=120 \
    UV_NO_CACHE=1 \
    UV_PYTHON_DOWNLOADS=never

# Set working directory
WORKDIR /app

# Install the locked dependencies first, so source changes reuse this layer
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project

# Copy source code and install the project
COPY src/ ./src/
RUN uv sync --locked --no-dev --no-editable

ENV PATH="/app/.venv/bin:$PATH"

# Expose the port that the app will run on
EXPOSE 8080

# Set the entry point
ENTRYPOINT ["anomaly-reaper-api"]
CMD ["--port", "8080", "--host", "0.0.0.0"]
