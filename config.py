"""Configuration module for DSPy RAG system."""
import os
from pathlib import Path

# API Keys
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# Paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
SCHEMAS_DIR = PROJECT_ROOT / "schemas"

# Embedding Model
EMBEDDING_MODEL = "Alibaba-NLP/gte-base-en-v1.5"
EMBEDDING_DIM = 768

# Retrieval Settings
DEFAULT_TOP_K = 6
RETRY_TOP_K = 12  # Expanded k for judge veto retry

# OCR Settings
OCR_DPI = 300
TESSERACT_CMD = os.getenv("TESSERACT_CMD", None)  # None uses system default

# DSPy Settings
DEFAULT_LM = "openai/gpt-4o-mini"
REACT_MAX_ITERS = 10

# FastAPI Settings
API_HOST = "0.0.0.0"
API_PORT = 8000