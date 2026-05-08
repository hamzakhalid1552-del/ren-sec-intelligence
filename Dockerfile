# Single-stage image for both API and UI services. We deliberately keep this
# in one Dockerfile (varying the start command in compose) so test/build/cache
# behavior is identical for every service that runs Python code.

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/root/.cache/huggingface

# - libgomp1: required by the OpenMP-linked torch/numpy wheels
# - curl: used by the healthcheck and (during dev) ad hoc poking
# - ca-certificates: outbound TLS to EDGAR / HF
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgomp1 \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy only the dependency manifest first so dep installs cache across source edits.
COPY pyproject.toml ./

# Install runtime dependencies. We avoid `pip install -e .` here because the
# source tree is mounted/copied separately and the package is added to
# PYTHONPATH (via the WORKDIR + src layout) at runtime.
RUN pip install --upgrade pip \
    && pip install \
        "httpx>=0.27" \
        "beautifulsoup4>=4.12" \
        "lxml>=5.2" \
        "pydantic>=2.7" \
        "pydantic-settings>=2.3" \
        "chromadb>=0.5" \
        "sentence-transformers>=3.0" \
        "ollama>=0.3" \
        "fastapi>=0.115" \
        "uvicorn[standard]>=0.30" \
        "redis>=5.0" \
        "sse-starlette>=2.1" \
        "streamlit>=1.36" \
        "rapidfuzz>=3.9" \
        "tenacity>=8.5" \
        "python-dotenv>=1.0" \
        "requests>=2.32"

# Copy the application source.
COPY src ./src
COPY scripts ./scripts

# Make the package importable without an editable install.
ENV PYTHONPATH=/app/src

# Where Chroma persistence and the EDGAR cache live. Compose maps a named
# volume here so re-creating the container does not lose the index.
RUN mkdir -p /app/data
ENV CHROMA_PERSIST_DIR=/app/data/chroma \
    FILINGS_CACHE_DIR=/app/data/filings

# Default command runs the API. The UI service overrides this in compose.
EXPOSE 8000 8501
CMD ["uvicorn", "ren_sec.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
