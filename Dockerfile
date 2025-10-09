# Production-ready multi-stage Docker build
FROM python:3.11-slim AS base

# Set production environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_CACHE_DIR=/tmp/uv-cache

# Install system dependencies
RUN apt-get update && apt-get install -y \
    tesseract-ocr \
    tesseract-ocr-eng \
    libglib2.0-0 \
    libgomp1 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgl1-mesa-dev \
    curl \
    pkg-config \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# Create non-root user for security
RUN groupadd -r appgroup && useradd -r -g appgroup appuser

# Create app directory
WORKDIR /app

# Install UV package manager
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

# Copy dependency files first (for better caching)
COPY pyproject.toml ./

# Install dependencies using uv
RUN uv venv /opt/venv && \
    . /opt/venv/bin/activate && \
    uv pip install \
        dspy-ai \
        fastapi \
        uvicorn[standard] \
        numpy \
        faiss-cpu \
        sentence-transformers \
        pymupdf \
        pdfplumber \
        "camelot-py[cv]" \
        opencv-python-headless \
        pytesseract \
        pillow \
        "pydantic>=2" \
        mlflow \
        psycopg2-binary && \
    rm -rf /tmp/uv-cache

# Copy application code
COPY --chown=appuser:appgroup . .

# Create required directories with proper permissions
RUN mkdir -p data schemas logs /tmp/dspy_cache /tmp/matplotlib && \
    chown -R appuser:appgroup /app /tmp/dspy_cache /tmp/matplotlib

# Set environment variables for caching and home directory
ENV HOME=/tmp \
    DSPY_CACHE_DIR=/tmp/dspy_cache \
    MPLCONFIGDIR=/tmp/matplotlib \
    FONTCONFIG_PATH=/tmp

# Switch to non-root user
USER appuser

# Set PATH to use virtual environment
ENV PATH="/opt/venv/bin:$PATH"

# Expose port
EXPOSE 8000

# Health check using the new health endpoint
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Production-ready command
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
