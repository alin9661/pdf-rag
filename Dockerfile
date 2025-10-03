# Multi-stage build for DSPy RAG+Extract system
FROM python:3.11-slim as base

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies including Tesseract OCR
RUN apt-get update && apt-get install -y \
    tesseract-ocr \
    tesseract-ocr-eng \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create app directory
WORKDIR /app

# Copy dependency files
COPY pyproject.toml ./

# Install UV package manager
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.cargo/bin:${PATH}"

# Install Python dependencies
RUN uv pip install --system --no-cache \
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
    psycopg2-binary

# Copy application code
COPY . .

# Create data and schemas directories
RUN mkdir -p data schemas

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/ || exit 1

# Run the application
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
