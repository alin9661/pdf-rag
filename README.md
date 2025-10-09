# DSPy RAG+Extract System

Production-ready Python project for RAG over PDFs with structured JSON extraction, powered by DSPy multi-agent ReAct orchestration.

## Features

- **PDF Ingestion**: Text + tables + OCR fallback for scanned pages
- **Embeddings**: Alibaba-NLP/gte-base-en-v1.5 (768-dim, balanced quality/speed)
- **Vector Store**: FAISS inner-product index
- **DSPy Orchestration**: ReAct agent with search, answer, and extract tools
- **Judge Verification**: Automatic retry with expanded context on veto
- **Strict JSON**: JSONAdapter with TwoStepAdapter fallback
- **FastAPI**: Production-ready REST API
- **MLFlow Integration**: Experiment tracking, metrics, and model versioning
- **Docker Support**: Complete containerization with profiles for development and production

## Architecture

```
PDF → PyMuPDF (text/blocks) → pdfplumber/Camelot (tables) → Tesseract (OCR fallback)
    ↓
Normalize to Markdown + CSV
    ↓
Embed (gte-base-en-v1.5) → FAISS Index
    ↓
Query → Retrieve (top-k) → DSPy ReAct Agent
    ↓
Answer (RAG) + Judge → Extract (JSON) → API Response
```

## Quick Start

### Prerequisites
- Python 3.10+
- [uv](https://docs.astral.sh/uv/) package manager
- OpenAI API key

### Setup
```bash
# 1. Setup development environment
python scripts.py setup

# 2. Copy environment file and add your OpenAI API key
cp .env.example .env
# Edit .env and add: OPENAI_API_KEY=sk-your-key-here

# 3. Start the server
python scripts.py serve
```

The API will be available at `http://localhost:8000` with interactive docs at `/docs`.

### Docker Deployment
```bash
# Setup environment
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY

# Start services
python scripts.py docker-up
```

### Option 2: Local Installation

#### Prerequisites

- Python 3.10+
- UV package manager
- Tesseract OCR (for scanned PDFs)

#### Install Tesseract

**macOS:**
```bash
brew install tesseract
```

**Ubuntu/Debian:**
```bash
sudo apt-get install tesseract-ocr
```

**Windows:**
Download from: https://github.com/UB-Mannheim/tesseract/wiki

#### Install Dependencies

```bash
# Install UV if not already installed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install project dependencies
uv add dspy-ai fastapi uvicorn[standard] numpy faiss-cpu sentence-transformers \
       pymupdf pdfplumber camelot-py[cv] opencv-python-headless pytesseract pillow pydantic

# Install dev dependencies
uv add --group dev pytest mypy
```

#### Environment Setup

```bash
# Copy example env file
cp .env.example .env

# Edit .env and add your OpenAI API key
# OPENAI_API_KEY=sk-your-key-here
```

## Usage

### Start the Server

**With Docker:**
```bash
make docker-up
# or
docker-compose up -d
```

**Without Docker:**
```bash
uv run uvicorn app:app --reload --port 8000
# or
make serve
```

The API will be available at `http://localhost:8000`

### API Endpoints

#### Health Check
```bash
curl http://localhost:8000/
```

#### Ingest PDFs
```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"paths": ["data/sample.pdf", "data/research_paper.pdf"]}'
```

#### Ask Questions
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the key findings on page 3?", "k": 6}'
```

#### Extract Structured Data
```bash
# Using schema hint
curl -X POST http://localhost:8000/extract \
  -H "Content-Type: application/json" \
  -d '{
    "schema_hint": {
      "title": "",
      "authors": [],
      "published": "",
      "abstract": ""
    },
    "query": "extract paper metadata",
    "k": 6
  }'
```

## Project Structure

```
dspy_ragx/
├── pyproject.toml          # UV project configuration
├── README.md               # This file
├── .env.example            # Environment variables template
├── app.py                  # FastAPI application
├── config.py               # Configuration settings
├── dspy_setup.py           # DSPy initialization
├── adapters.py             # JSON adapters (JSONAdapter, TwoStepAdapter)
├── modules.py              # DSPy signatures and predictors
├── agent.py                # ReAct agent orchestration
├── embed.py                # Embedding module (gte-base-en-v1.5)
├── ingest.py               # PDF parsing (text + tables + OCR)
├── vector_store.py         # FAISS vector store
├── retrieval.py            # Corpus management and search
├── schemas/                # JSON schema examples
│   ├── research_paper.json
│   └── generic_facts.json
├── tests/                  # Test suite
│   ├── test_retrieval.py
│   ├── test_json_extraction.py
│   └── test_judge.py
└── data/                   # Place PDFs here (gitignored)
```

## Testing

```bash
# Run all tests
uv run pytest tests/ -v

# Run specific test file
uv run pytest tests/test_retrieval.py -v

# Run with coverage
uv run pytest tests/ --cov=. --cov-report=html
```

## DSPy Optimization

The system supports DSPy optimization using BootstrapFewShot and MIPROv2:

```python
from dspy.teleprompt import BootstrapFewShot, MIPROv2
from modules import RAGModule

# Create training examples
trainset = [
    dspy.Example(question="...", answer="...").with_inputs("question"),
    # ... more examples
]

# Bootstrap few-shot examples
bootstrap = BootstrapFewShot(metric=your_metric)
compiled_rag = bootstrap.compile(RAGModule(retrieve_fn), trainset=trainset)

# Further optimize with MIPROv2
mipro = MIPROv2(metric=your_metric, num_candidates=10)
optimized_rag = mipro.compile(compiled_rag, trainset=trainset, valset=valset)

# Save compiled module
optimized_rag.save("compiled_rag.json")
```

## Configuration

Key settings in [`config.py`](config.py:1):

- `EMBEDDING_MODEL`: Alibaba-NLP/gte-base-en-v1.5
- `DEFAULT_TOP_K`: 6 (retrieval results)
- `RETRY_TOP_K`: 12 (expanded k on judge veto)
- `OCR_DPI`: 300 (OCR resolution)
- `REACT_MAX_ITERS`: 10 (agent iterations)
- `DEFAULT_LM`: openai/gpt-4o-mini

## PDF Parsing Details

### Text Extraction
- Uses PyMuPDF [`get_text("blocks")`](https://pymupdf.readthedocs.io/en/latest/page.html#Page.get_text) for structured text blocks
- Preserves bounding boxes for spatial context
- Sorts blocks for natural reading order

### Table Extraction
1. Try Camelot with `flavor="lattice"` (for bordered tables)
2. Fallback to Camelot `flavor="stream"` (for borderless tables)
3. Final fallback to pdfplumber [`extract_table()`](https://github.com/jsvine/pdfplumber#table-extraction)
4. Convert to CSV format for embedding

### OCR Fallback
- Detects scanned pages (< 5 chars of text)
- Renders at 300 DPI
- Uses Tesseract OCR
- Stores as text blocks

## Example Schemas

### Research Paper
```json
{
  "title": "",
  "authors": [],
  "published": "",
  "abstract": "",
  "keywords": [],
  "doi": ""
}
```

### Generic Facts
```json
{
  "facts": [],
  "source": "",
  "confidence": ""
}
```

## Troubleshooting

### Tesseract Not Found
```bash
# Set custom path in .env
TESSERACT_CMD=/usr/local/bin/tesseract
```

### FAISS Installation Issues
```bash
# Use CPU version
uv add faiss-cpu

# Or GPU version (requires CUDA)
uv add faiss-gpu
```

### Memory Issues with Large PDFs
- Process PDFs in batches
- Reduce `DEFAULT_TOP_K` in config
- Use pagination for large corpora

## Performance Tips

1. **Batch Ingestion**: Ingest multiple PDFs in one request
2. **Adjust k**: Start with k=6, increase if needed
3. **Cache Embeddings**: Embeddings are computed once during ingestion
4. **Use GPU**: Install `faiss-gpu` for faster search on large corpora

## License

MIT

## Documentation

- **[QUICKSTART-DOCKER.md](QUICKSTART-DOCKER.md)** - 5-minute Docker setup guide
- **[DOCKER.md](DOCKER.md)** - Complete Docker deployment documentation
- **[MLFLOW.md](MLFLOW.md)** - MLFlow experiment tracking guide
- **[TUTORIAL.md](TUTORIAL.md)** - Comprehensive system tutorial
- **[README.md](README.md)** - This file (project overview)

## References

- [DSPy Documentation](https://dspy.ai/)
- [DSPy ReAct Agent](https://dspy.ai/api/modules/ReAct/)
- [DSPy Optimizers](https://dspy.ai/api/optimizers/BootstrapFewShot/)
- [DSPy Adapters](https://dspy.ai/api/adapters/JSONAdapter/)
- [PyMuPDF](https://pymupdf.readthedocs.io/)
- [Camelot](https://camelot-py.readthedocs.io/)
- [pdfplumber](https://github.com/jsvine/pdfplumber)