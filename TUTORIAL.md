# DSPy RAG+Extract System - Complete Tutorial

A comprehensive guide to running the DSPy RAG+Extract system from start to finish, including setup, PDF ingestion, querying, and system architecture.

---

## Table of Contents

1. [Initial Setup](#1-initial-setup)
2. [PDF Ingestion Process](#2-pdf-ingestion-process)
3. [Starting the FastAPI Server](#3-starting-the-fastapi-server)
4. [Making Queries](#4-making-queries)
5. [System Architecture](#5-system-architecture)
6. [Testing and Validation](#6-testing-and-validation)
7. [Troubleshooting](#7-troubleshooting)

---

## 1. Initial Setup

### Prerequisites

Before starting, ensure you have:
- **Python 3.10+** installed
- **UV package manager** (recommended) or pip
- **Tesseract OCR** for scanned PDF processing
- An **OpenAI API key** (or Anthropic/other supported LLM provider)

### Step 1.1: Install UV Package Manager

UV is a fast Python package manager. Install it if you don't have it:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

For other installation methods, see: https://docs.astral.sh/uv/getting-started/installation/

### Step 1.2: Install Tesseract OCR

Tesseract is required for extracting text from scanned PDFs using OCR.

**On macOS:**
```bash
brew install tesseract
```

**On Ubuntu/Debian:**
```bash
sudo apt-get update
sudo apt-get install tesseract-ocr
```

**On Windows:**
Download from: https://github.com/UB-Mannheim/tesseract/wiki

### Step 1.3: Clone and Navigate to Project

```bash
cd /path/to/dspy_ragx
```

### Step 1.4: Install Dependencies

Use the Makefile for quick installation:

```bash
# For production use
make install

# For development (includes pytest, mypy)
make dev-install
```

**What these commands do:**

- `make install`: Installs all production dependencies including:
  - `dspy-ai`: DSPy framework for LLM orchestration
  - `fastapi` & `uvicorn`: Web framework and ASGI server
  - `faiss-cpu`: Vector database for similarity search
  - `sentence-transformers`: Embedding model support
  - `pymupdf`, `pdfplumber`, `camelot-py`: PDF parsing libraries
  - `pytesseract`, `pillow`: OCR and image processing
  - `pydantic`: Data validation

- `make dev-install`: Additionally installs development tools:
  - `pytest`: Testing framework
  - `mypy`: Static type checker

**Manual installation (if not using Make):**

```bash
uv add dspy-ai fastapi uvicorn[standard] numpy faiss-cpu sentence-transformers \
       pymupdf pdfplumber camelot-py[cv] opencv-python-headless pytesseract pillow pydantic

# For development dependencies
uv add --group dev pytest mypy
```

### Step 1.5: Configure Environment Variables

Create your environment file from the example:

```bash
cp .env.example .env
```

Edit the `.env` file and add your API keys:

```bash
# Required: OpenAI API Key
OPENAI_API_KEY=sk-your-actual-key-here

# Optional: Custom Tesseract path (if not in system PATH)
# TESSERACT_CMD=/usr/local/bin/tesseract
```

**API Key Configuration:**

- **OpenAI**: Get your API key from https://platform.openai.com/api-keys
- **Anthropic** (alternative): If using Claude models, you'll need to modify `config.py` to set `DEFAULT_LM = "anthropic/claude-3-5-sonnet-20241022"` and add `ANTHROPIC_API_KEY` to your `.env` file

The system is now configured to use OpenAI's GPT-4o-mini by default (see `config.py`).

### Step 1.6: Verify Installation

Check that everything is installed correctly:

```bash
# List installed packages
uv pip list

# Check Python version
python --version

# Verify Tesseract installation
tesseract --version
```

---

## 2. PDF Ingestion Process

The ingestion pipeline processes PDFs through multiple stages to extract all available information.

### Step 2.1: Prepare Your PDFs

Place your PDF files in the `data/` directory:

```bash
mkdir -p data
cp /path/to/your/documents/*.pdf data/
```

**Supported PDF types:**
- Text-based PDFs (standard documents)
- PDFs with tables (bordered and borderless)
- Scanned/image PDFs (processed with OCR)
- Mixed PDFs (combination of text, tables, and images)

### Step 2.2: Understanding the Ingestion Pipeline

The ingestion process (`ingest.py`) follows these steps:

#### **Stage 1: Text Extraction**

Uses PyMuPDF's `get_text("blocks")` method to extract structured text blocks:

```python
# From ingest.py
def _page_text_blocks(page: fitz.Page) -> List[Dict]:
    blocks = page.get_text("blocks", sort=True)  # sort=True for natural reading order
    # Returns blocks with: text content, bounding boxes, and page numbers
```

**Features:**
- Preserves spatial layout with bounding boxes
- Maintains natural reading order
- Captures page numbers for citation

#### **Stage 2: Table Extraction**

Multi-strategy approach for table detection:

1. **Camelot "lattice"** (bordered tables): Best for tables with visible borders
2. **Camelot "stream"** (borderless tables): Fallback for tables without borders
3. **pdfplumber** (final fallback): Alternative table detection

```python
# From ingest.py
# Try Camelot with lattice flavor first
cams = camelot.read_pdf(path, pages="all", flavor="lattice")
if cams.n == 0:
    # Fallback to stream flavor
    cams = camelot.read_pdf(path, pages="all", flavor="stream")
```

Tables are converted to CSV format for embedding:

```python
# Normalize tables to CSV strings
for t in tables:
    sio = io.StringIO()
    csv.writer(sio).writerows(t["rows"])
    t["csv"] = sio.getvalue()
```

#### **Stage 3: OCR Fallback**

For scanned pages (detected when text content < 5 characters):

```python
# From ingest.py
def _is_scanned(page: fitz.Page) -> bool:
    return len(page.get_text("text").strip()) < 5

def _page_ocr(page: fitz.Page) -> List[Dict]:
    pix = page.get_pixmap(dpi=OCR_DPI)  # OCR_DPI = 300 by default
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    t = pytesseract.image_to_string(img)
    return [{"type": "ocr_text", "text": t.strip(), "bbox": None}]
```

**OCR Configuration:**
- DPI: 300 (configurable in `config.py` via `OCR_DPI`)
- Engine: Tesseract OCR
- Format: Plain text output

#### **Stage 4: Embedding Generation**

All extracted content (text blocks and CSV tables) is embedded using the Alibaba-NLP/gte-base-en-v1.5 model:

```python
# From embed.py
def embed_texts(texts: list[str]) -> np.ndarray:
    model = SentenceTransformer(EMBEDDING_MODEL)  # "Alibaba-NLP/gte-base-en-v1.5"
    embs = model.encode(
        texts,
        normalize_embeddings=True,  # L2 normalization for cosine similarity
        batch_size=64,
        show_progress_bar=False
    )
    return np.asarray(embs, dtype="float32")
```

**Model Characteristics:**
- **Model**: Alibaba-NLP/gte-base-en-v1.5
- **Dimensions**: 768
- **Normalization**: L2-normalized for cosine similarity (via inner product)
- **Performance**: Balanced quality and speed
- **Batch size**: 64 documents at a time

#### **Stage 5: FAISS Vector Indexing**

Embeddings are stored in a FAISS inner-product index:

```python
# From vector_store.py
class VectorStore:
    def __init__(self, d: int):
        self.index = faiss.IndexFlatIP(d)  # Inner product index
        
    def add(self, ids: List[str], vecs: np.ndarray, payloads: List[Dict[str, Any]]):
        self.index.add(vecs.astype("float32"))
        self.ids.extend(ids)
        # Store metadata for retrieval
```

**Index Properties:**
- **Type**: `IndexFlatIP` (Inner Product)
- **Why IP?**: With L2-normalized vectors, inner product = cosine similarity
- **Metadata**: Each vector stores source file, page number, type, and bounding box

### Step 2.3: Run the Ingestion

**Option A: Via API (Server Running)**

First, start the server (see Section 3), then:

```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"paths": ["data/research_paper.pdf", "data/technical_doc.pdf"]}'
```

**Example response:**
```json
{
  "status": "ok",
  "docs": 2,
  "indexed_items": 147
}
```

**Option B: Via Python Script**

You can also ingest programmatically:

```python
from ingest import parse_pdf
from retrieval import Corpus

# Parse PDFs
parsed_docs = []
for pdf_path in ["data/paper1.pdf", "data/paper2.pdf"]:
    parsed = parse_pdf(pdf_path)
    parsed_docs.append(parsed)

# Build corpus
corpus = Corpus()
corpus.build_from_parsed(parsed_docs)
print(f"Indexed {corpus.size()} items")
```

### Step 2.4: Verify Ingestion

Check that documents were properly indexed:

```bash
curl http://localhost:8000/
```

**Expected response:**
```json
{
  "status": "ok",
  "corpus_size": 147,
  "agent_ready": true
}
```

---

## 3. Starting the FastAPI Server

The FastAPI server (`app.py`) exposes REST endpoints for querying and extraction.

### Step 3.1: Start the Server

**Option A: Using Makefile (Recommended)**

```bash
make serve
```

**Option B: Using uvicorn directly**

```bash
uv run uvicorn app:app --reload --port 8000
```

**Option C: Running app.py as script**

```bash
python app.py
```

**Server startup process:**

1. Loads environment variables from `.env`
2. Initializes DSPy with configured LLM (`dspy_setup.py`)
3. Creates empty Corpus for document storage
4. Initializes AgentWrapper with ReAct orchestration
5. Starts FastAPI server on `http://localhost:8000`

**Startup log output:**
```
INFO:     Started server process
INFO:     Waiting for application startup.
✓ DSPy RAG+Extract system initialized
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000
```

### Step 3.2: Available API Endpoints

#### **1. Health Check: GET /**

Check system status:

```bash
curl http://localhost:8000/
```

**Response:**
```json
{
  "status": "ok",
  "corpus_size": 147,
  "agent_ready": true
}
```

#### **2. Ingest PDFs: POST /ingest**

Upload and index PDF documents:

**Request:**
```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"paths": ["data/sample.pdf"]}'
```

**Request Schema:**
```json
{
  "paths": ["string"]  // Array of PDF file paths
}
```

**Response:**
```json
{
  "status": "ok",
  "docs": 1,           // Number of PDFs processed
  "indexed_items": 73  // Total chunks/tables indexed
}
```

#### **3. Ask Questions: POST /ask**

Query documents using RAG:

**Request:**
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What are the main findings of the study?",
    "k": 6
  }'
```

**Request Schema:**
```json
{
  "question": "string",     // Your question
  "k": 6                    // Optional: number of retrieval results (default: 6)
}
```

**Response:**
```json
{
  "answer": "The main findings include...",
  "citations": [
    "research_paper.pdf#p3#t42",
    "research_paper.pdf#p5#table12"
  ]
}
```

#### **4. Extract Structured Data: POST /extract**

Extract information according to a JSON schema:

**Request:**
```bash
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

**Request Schema:**
```json
{
  "schema_hint": {         // JSON schema or dict structure
    "field1": "type",
    "field2": []
  },
  "query": "string",       // Optional: query to guide retrieval
  "k": 6                   // Optional: number of retrieval results
}
```

**Response:**
```json
{
  "extraction": {
    "title": "Deep Learning for Natural Language Processing",
    "authors": ["John Doe", "Jane Smith"],
    "published": "2024-01-15",
    "abstract": "This paper presents..."
  },
  "citations": [
    "paper.pdf#p1#t0",
    "paper.pdf#p1#t1"
  ]
}
```

### Step 3.3: Interactive API Documentation

FastAPI automatically generates interactive documentation:

**Swagger UI:** http://localhost:8000/docs
- Interactive endpoint testing
- Request/response schemas
- Try-it-out functionality

**ReDoc:** http://localhost:8000/redoc
- Clean, readable documentation
- Schema exploration

---

## 4. Making Queries

### 4.1: Question-Answering Workflow

The RAG (Retrieval-Augmented Generation) system follows this workflow:

```
User Question → Retrieval → Context Building → Answer Generation → Judge Verification → Response
```

#### **Example: Basic Question**

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What machine learning frameworks are discussed?",
    "k": 6
  }'
```

**Response:**
```json
{
  "answer": "The document discusses TensorFlow, PyTorch, and JAX as the primary machine learning frameworks. TensorFlow is noted for its production deployment capabilities, PyTorch for research flexibility, and JAX for high-performance computing.",
  "citations": [
    "ml_guide.pdf#p12#t45",
    "ml_guide.pdf#p13#t47",
    "ml_guide.pdf#p13#t48"
  ]
}
```

#### **Example: Table-Based Question**

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What are the benchmark results for model accuracy?",
    "k": 10
  }'
```

The system retrieves both text and table data, with tables formatted as CSV:

```json
{
  "answer": "Based on the benchmark table, GPT-4 achieved 95% accuracy, BERT reached 92%, and T5 scored 89% on the evaluation dataset.",
  "citations": [
    "benchmarks.pdf#p5#table3",
    "benchmarks.pdf#p5#t28"
  ]
}
```

#### **Adjusting Retrieval with `k` Parameter**

The `k` parameter controls how many chunks are retrieved:

- **k=3-6**: Fast, focused retrieval for specific questions
- **k=6-10**: Default, balanced retrieval (recommended)
- **k=10-20**: Comprehensive retrieval for complex questions

**Note**: If the judge verification fails (answer not supported by context), the system automatically retries with `RETRY_TOP_K=12` (configurable in `config.py`).

### 4.2: Structured Extraction Workflow

Extract structured data using predefined schemas:

```
Query → Retrieval → Context Building → JSON Extraction → Schema Validation → Response
```

#### **Example: Research Paper Metadata**

```bash
curl -X POST http://localhost:8000/extract \
  -H "Content-Type: application/json" \
  -d '{
    "schema_hint": {
      "title": "",
      "authors": [],
      "published": "",
      "abstract": "",
      "keywords": [],
      "doi": ""
    },
    "query": "extract research paper metadata from first pages",
    "k": 8
  }'
```

**Response:**
```json
{
  "extraction": {
    "title": "Attention Is All You Need",
    "authors": [
      "Ashish Vaswani",
      "Noam Shazeer",
      "Niki Parmar",
      "Jakob Uszkoreit"
    ],
    "published": "2017-06-12",
    "abstract": "The dominant sequence transduction models are based on complex recurrent or convolutional neural networks...",
    "keywords": ["transformer", "attention mechanism", "neural machine translation"],
    "doi": "10.48550/arXiv.1706.03762"
  },
  "citations": [
    "transformer_paper.pdf#p1#t0",
    "transformer_paper.pdf#p1#t1",
    "transformer_paper.pdf#p1#t2"
  ]
}
```

#### **Example: Generic Facts Extraction**

Use the provided `generic_facts.json` schema:

```bash
curl -X POST http://localhost:8000/extract \
  -H "Content-Type: application/json" \
  -d '{
    "schema_hint": {
      "facts": [],
      "source": "",
      "topic": "",
      "confidence": ""
    },
    "query": "extract key facts about neural networks",
    "k": 6
  }'
```

**Response:**
```json
{
  "extraction": {
    "facts": [
      "Neural networks consist of interconnected layers of nodes",
      "Backpropagation is used to train neural networks",
      "Activation functions introduce non-linearity",
      "Deep learning uses networks with many hidden layers"
    ],
    "source": "Chapter 3: Neural Network Fundamentals",
    "topic": "Neural Network Architecture",
    "confidence": "high"
  },
  "citations": [
    "textbook.pdf#p45#t123",
    "textbook.pdf#p46#t127"
  ]
}
```

#### **Using Schema Files**

Load schema from the `schemas/` directory:

```python
import json
from pathlib import Path

# Load research paper schema
schema_path = Path("schemas/research_paper.json")
with open(schema_path) as f:
    schema = json.load(f)

# Make extraction request
# ... use schema in API call
```

**Available schemas:**
- `schemas/research_paper.json`: Academic paper metadata
- `schemas/generic_facts.json`: General fact extraction with entities and dates

### 4.3: Python Client Examples

For programmatic access:

```python
import requests

BASE_URL = "http://localhost:8000"

# Question-answering
def ask_question(question: str, k: int = 6):
    response = requests.post(
        f"{BASE_URL}/ask",
        json={"question": question, "k": k}
    )
    return response.json()

# Extraction
def extract_data(schema: dict, query: str = "extract data", k: int = 6):
    response = requests.post(
        f"{BASE_URL}/extract",
        json={
            "schema_hint": schema,
            "query": query,
            "k": k
        }
    )
    return response.json()

# Usage
result = ask_question("What are the main contributions?")
print(result["answer"])
print(f"Citations: {', '.join(result['citations'])}")
```

---

## 5. System Architecture

### 5.1: Architecture Overview

The DSPy RAG+Extract system follows a modular architecture:

```
┌─────────────────────────────────────────────────────────────┐
│                    FastAPI Application (app.py)             │
│                                                               │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐  │
│  │   /ingest    │    │     /ask     │    │   /extract   │  │
│  └──────┬───────┘    └──────┬───────┘    └──────┬───────┘  │
└─────────┼──────────────────┼──────────────────┼─────────────┘
          │                   │                   │
          ▼                   ▼                   ▼
┌─────────────────────────────────────────────────────────────┐
│              AgentWrapper (agent.py)                         │
│                                                               │
│  ┌─────────────────────────────────────────────────────┐   │
│  │       DSPy ReAct Agent (multi-tool orchestration)   │   │
│  │  ┌────────┐  ┌────────┐  ┌────────┐                │   │
│  │  │ search │  │ answer │  │extract │                 │   │
│  │  └────────┘  └────────┘  └────────┘                 │   │
│  └─────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
          │                   │                   │
          ▼                   ▼                   ▼
┌─────────────────┐  ┌──────────────────┐  ┌─────────────────┐
│ Retrieval       │  │ DSPy Modules     │  │ Adapters        │
│ (retrieval.py)  │  │ (modules.py)     │  │ (adapters.py)   │
│                 │  │                  │  │                 │
│ - Corpus        │  │ - Answerer       │  │ - JSONAdapter   │
│ - search()      │  │ - Extractor      │  │ - TwoStepAdapter│
└────────┬────────┘  │ - Judge          │  └─────────────────┘
         │           │ - RAGModule      │
         ▼           └──────────────────┘
┌─────────────────┐
│ Vector Store    │          ┌─────────────────┐
│ (vector_store.py│◄─────────┤ Embedding       │
│                 │          │ (embed.py)      │
│ - FAISS Index   │          │                 │
│ - IndexFlatIP   │          │ - gte-base-v1.5 │
└─────────────────┘          │ - 768 dims      │
         ▲                   └─────────────────┘
         │
         │
┌────────┴─────────┐
│ PDF Ingestion    │
│ (ingest.py)      │
│                  │
│ - PyMuPDF (text) │
│ - Camelot (tables)│
│ - Tesseract (OCR) │
└──────────────────┘
```

### 5.2: Component Deep Dive

#### **DSPy Orchestration (dspy_setup.py)**

DSPy is configured at startup with the default language model:

```python
# From dspy_setup.py
import dspy
from config import DEFAULT_LM, OPENAI_API_KEY

os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

# Configure DSPy with default LM (openai/gpt-4o-mini)
lm = dspy.LM(DEFAULT_LM)
dspy.configure(lm=lm)
```

**What DSPy provides:**
- **Signatures**: Type-safe input/output definitions for LLM calls
- **Predictors**: Composable LLM modules (`Predict`, `ChainOfThought`, `ReAct`)
- **Adapters**: JSON parsing and validation
- **Optimization**: Few-shot learning and prompt optimization (BootstrapFewShot, MIPROv2)

#### **ReAct Agent Workflow (agent.py)**

The ReAct (Reasoning + Acting) agent follows this loop:

```
1. Receive user request
2. THINK: What tool should I use?
3. ACT: Call selected tool (search/answer/extract)
4. OBSERVE: Process tool output
5. THINK: Do I have enough information?
6. If NO → Go to step 3
7. If YES → Return final answer
```

**Tools available:**

```python
# From agent.py

@dspy.tool
def search(query: str, k: int = 6) -> dict:
    """Search corpus for relevant content"""
    snips, tables, ids = retrieve_fn(query, k)
    return {"snips": snips, "tables": tables, "ids": ids, "count": ...}

@dspy.tool
def answer(question: str, snips: list[str], tables: list[str], ids: list[str]) -> dict:
    """Generate answer with judge verification"""
    # Build context from snips and tables
    # Call Answerer module
    # Verify with Judge module
    return {"answer": ..., "citations": ..., "ok": ...}

@dspy.tool
def extract(schema_hint: str, snips: list[str], tables: list[str]) -> dict:
    """Extract structured data per schema"""
    # Build context
    # Call Extractor with JSONAdapter
    return {...}
```

**Agent configuration:**

```python
# From agent.py
agent = dspy.ReAct(
    OrchestrateSig,           # Signature defining inputs/outputs
    tools=[search, answer, extract],  # Available tools
    max_iters=REACT_MAX_ITERS  # Max iterations (default: 10)
)
```

#### **Adapters for Strict JSON (adapters.py)**

Ensures LLM outputs valid JSON:

```python
# From adapters.py

# Primary: JSONAdapter (native function-calling)
json_adapter = JSONAdapter()

# Fallback: TwoStepAdapter (generate then parse)
two_step_adapter = TwoStepAdapter(dspy.LM(DEFAULT_LM))

def get_adapter(prefer_two_step: bool = False):
    return two_step_adapter if prefer_two_step else json_adapter
```

**How it works:**

1. **JSONAdapter**: Uses OpenAI's function-calling API for structured output
2. **TwoStepAdapter**: 
   - Step 1: Generate JSON as text
   - Step 2: Parse and validate against schema
   - Retry if parsing fails

#### **DSPy Modules (modules.py)**

Defines the core DSPy components:

**1. Signatures** (Input/Output contracts):

```python
class RAGSig(dspy.Signature):
    """Answer using ONLY provided context; include citations."""
    context: str = dspy.InputField(desc="Retrieved context")
    question: str = dspy.InputField(desc="User's question")
    answer: str = dspy.OutputField(desc="Answer based on context")
    citations: list[str] = dspy.OutputField(desc="Source IDs")

class ExtractSig(dspy.Signature):
    """Return STRICT JSON per schema_hint using ONLY provided context."""
    context: str = dspy.InputField(desc="Retrieved context")
    schema_hint: str = dspy.InputField(desc="JSON schema")
    extraction: dict = dspy.OutputField(desc="Extracted structured data")

class FactJudgeSig(dspy.Signature):
    """Is the answer fully supported by context?"""
    context: str = dspy.InputField(desc="Source context")
    answer: str = dspy.InputField(desc="Answer to verify")
    factually_correct: bool = dspy.OutputField(desc="True if supported")
```

**2. Predictors** (LLM wrappers):

```python
Answerer = dspy.Predict(RAGSig)
Extractor = dspy.Predict(ExtractSig)
Judge = dspy.ChainOfThought(FactJudgeSig)  # Includes reasoning
```

**3. RAGModule** (Complete RAG with retry):

```python
class RAGModule(dspy.Module):
    def forward(self, question: str, k: int = 6):
        # Retrieve
        text_snips, table_csvs, ids = self.retrieve_fn(question, k)
        ctx = self._build_context(text_snips, table_csvs)
        
        # Answer
        pred = self.answerer(context=ctx, question=question)
        
        # Judge verification
        judge_result = self.judge(context=ctx, answer=pred.answer)
        
        # Retry with expanded k if judge vetoes
        if not judge_result.factually_correct and k < self.retry_k:
            text_snips, table_csvs, ids = self.retrieve_fn(question, self.retry_k)
            ctx = self._build_context(text_snips, table_csvs)
            pred = self.answerer(context=ctx, question=question)
        
        return pred
```

#### **Vector Store Management (vector_store.py)**

FAISS-based similarity search:

```python
class VectorStore:
    def __init__(self, d: int):
        # Inner product index (equivalent to cosine with normalized vectors)
        self.index = faiss.IndexFlatIP(d)
        self.ids: list[str] = []
        self.payloads: dict[str, Dict[str, Any]] = {}
    
    def add(self, ids: List[str], vecs: np.ndarray, payloads: List[Dict]):
        self.index.add(vecs.astype("float32"))
        self.ids.extend(ids)
        for i, p in zip(ids, payloads):
            self.payloads[i] = p
    
    def search(self, q: np.ndarray, k: int = 6) -> List[Dict]:
        D, I = self.index.search(q.astype("float32"), k)
        return [self.payloads[self.ids[idx]] for idx in I[0]]
```

**Why IndexFlatIP?**
- Flat index: Exact search (no approximation)
- IP (Inner Product): With L2-normalized embeddings, IP = cosine similarity
- Fast for small-to-medium corpora (<1M documents)

#### **Retrieval System (retrieval.py)**

Corpus manager coordinating embeddings and vector search:

```python
class Corpus:
    def build_from_parsed(self, parsed_docs: List[dict]):
        # Collect text items and tables
        # Generate embeddings in batch
        # Index in vector store with metadata
        vecs = embed_texts(texts)
        self.vs.add(ids, vecs, payloads)
    
    def search(self, query: str, k: int = 6):
        # Embed query
        qv = embed_texts([query])
        # Search vector store
        hits = self.vs.search(qv, k=k)
        # Separate text and tables
        return text_snips, table_csvs, ids
```

**Metadata structure:**

```python
payload = {
    "id": "document.pdf#p3#t42",  # Unique identifier
    "type": "text" | "table" | "ocr_text",
    "text": "content...",
    "meta": {
        "source": "document.pdf",
        "page": 3,
        "bbox": [x0, y0, x1, y1]  # For text blocks
    }
}
```

### 5.3: Data Flow Example

Let's trace a question through the system:

**User asks:** "What is the transformer architecture?"

```
1. FastAPI receives POST /ask {"question": "What is the transformer architecture?", "k": 6}

2. AgentWrapper.ask() is called
   └─> Calls ReAct agent with request="What is the transformer architecture?"

3. ReAct Agent THINKS: "I need to search for information"
   └─> Calls search(query="transformer architecture", k=6)

4. search tool execution:
   └─> retrieval.Corpus.search("transformer architecture", 6)
       └─> embed.embed_texts(["transformer architecture"])
           └─> Returns query vector (768-dim)
       └─> vector_store.VectorStore.search(query_vec, k=6)
           └─> FAISS returns 6 most similar chunks
       └─> Returns: (text_snips, table_csvs, ids)

5. ReAct Agent OBSERVES: Got 6 relevant chunks
   THINKS: "I have enough context, let me answer"
   └─> Calls answer(question=..., snips=..., tables=..., ids=...)

6. answer tool execution:
   └─> Builds context from snips and tables
   └─> modules.Answerer(context=ctx, question=question)
       └─> LLM generates answer based on context
   └─> modules.Judge(context=ctx, answer=answer)
       └─> LLM verifies answer is factually correct
       └─> Returns factually_correct=True
   └─> Returns: {"answer": "...", "citations": [...], "ok": True}

7. ReAct Agent THINKS: "Judge approved, I have the final answer"
   └─> Returns final_answer and citations

8. FastAPI formats and returns response
```

---

## 6. Testing and Validation

### 6.1: Running the Test Suite

Execute all tests:

```bash
# Run all tests with verbose output
make test

# Or directly with pytest
uv run pytest tests/ -v
```

**Expected output:**
```
tests/test_retrieval.py::test_embed_texts PASSED
tests/test_retrieval.py::test_vector_store PASSED
tests/test_retrieval.py::test_corpus_build_and_search PASSED
tests/test_retrieval.py::test_corpus_empty_search PASSED
tests/test_json_extraction.py::test_research_paper_schema_valid PASSED
tests/test_json_extraction.py::test_research_paper_schema_invalid PASSED
tests/test_json_extraction.py::test_generic_facts_schema_valid PASSED
tests/test_judge.py::test_judge_factually_correct PASSED
tests/test_judge.py::test_rag_module_retry_logic PASSED
tests/test_judge.py::test_context_building PASSED
======================== 10 passed in 3.42s =========================
```

### 6.2: Test Coverage

#### **test_retrieval.py**

Validates the embedding and retrieval pipeline:

**What it tests:**

1. **`test_embed_texts()`**: 
   - Verifies embeddings have correct dimensions (768)
   - Checks L2 normalization (norm ≈ 1.0)
   - Validates output dtype (float32)

2. **`test_vector_store()`**:
   - Tests adding vectors to FAISS index
   - Verifies search returns correct results
   - Checks similarity ranking (most similar first)

3. **`test_corpus_build_and_search()`**:
   - Tests full ingestion pipeline
   - Verifies text and table indexing
   - Checks search returns relevant results
   - Validates separation of text vs. table results

4. **`test_corpus_empty_search()`**:
   - Ensures graceful handling of empty corpus
   - Validates empty result handling

**Running retrieval tests:**
```bash
uv run pytest tests/test_retrieval.py -v
```

#### **test_json_extraction.py**

Validates JSON schema parsing and extraction:

**What it tests:**

1. **`test_research_paper_schema_valid()`**:
   - Validates correct research paper extraction
   - Tests Pydantic model validation
   - Checks required fields are present

2. **`test_research_paper_schema_invalid()`**:
   - Tests that missing required fields raise ValidationError
   - Ensures schema enforcement

3. **`test_generic_facts_schema_valid()`**:
   - Tests generic facts extraction
   - Validates array fields
   - Checks optional fields work correctly

4. **`test_json_schema_hint_format()`**:
   - Verifies schema hints are properly formatted as JSON strings
   - Tests JSON serialization

5. **`test_extraction_with_nested_structure()`**:
   - Tests complex nested schema extraction
   - Validates nested objects and arrays
   - Checks default values for optional nested fields

**Running extraction tests:**
```bash
uv run pytest tests/test_json_extraction.py -v
```

#### **test_judge.py**

Validates judge verification and retry logic:

**What it tests:**

1. **`test_judge_factually_correct()`**:
   - Tests judge module structure
   - Validates callable interface
   - Note: Requires LLM for full validation

2. **`test_rag_module_retry_logic()`**:
   - Tests retry mechanism on judge veto
   - Verifies `RETRY_TOP_K` expansion
   - Validates retrieval is called with correct k values

3. **`test_judge_veto_triggers_expansion()`**:
   - Mocks judge veto scenario
   - Verifies expanded retrieval is triggered
   - Tests k parameter adjustment

4. **`test_context_building()`**:
   - Tests context formatting from text and tables
   - Verifies proper section headers (# TEXT CONTENT, # TABLES)
   - Validates CSV table formatting

5. **`test_empty_context_building()`**:
   - Tests edge case of empty inputs
   - Verifies graceful handling

**Running judge tests:**
```bash
uv run pytest tests/test_judge.py -v
```

### 6.3: Integration Testing

Test the full pipeline end-to-end:

```python
# integration_test.py
import requests
from pathlib import Path

BASE_URL = "http://localhost:8000"

def test_full_pipeline():
    # 1. Check health
    response = requests.get(f"{BASE_URL}/")
    assert response.status_code == 200
    
    # 2. Ingest a document
    response = requests.post(
        f"{BASE_URL}/ingest",
        json={"paths": ["data/sample.pdf"]}
    )
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    
    # 3. Ask a question
    response = requests.post(
        f"{BASE_URL}/ask",
        json={"question": "What is the main topic?", "k": 6}
    )
    assert response.status_code == 200
    result = response.json()
    assert "answer" in result
    assert "citations" in result
    assert len(result["citations"]) > 0
    
    # 4. Extract structured data
    response = requests.post(
        f"{BASE_URL}/extract",
        json={
            "schema_hint": {"title": "", "summary": ""},
            "query": "extract document metadata",
            "k": 6
        }
    )
    assert response.status_code == 200
    result = response.json()
    assert "extraction" in result
    assert "title" in result["extraction"]

if __name__ == "__main__":
    test_full_pipeline()
    print("✓ All integration tests passed!")
```

Run with:
```bash
# Ensure server is running
make serve &

# Run integration test
python integration_test.py
```

### 6.4: Type Checking

Run static type analysis with mypy:

```bash
make lint

# Or directly
uv run mypy . --ignore-missing-imports
```

### 6.5: Code Coverage

Generate coverage report:

```bash
uv run pytest tests/ --cov=. --cov-report=html
```

View results:
```bash
open htmlcov/index.html
```

---

## 7. Troubleshooting

### 7.1: Common Issues and Solutions

#### **Problem: "OPENAI_API_KEY not set in environment"**

**Symptom:**
```
ValueError: OPENAI_API_KEY not set in environment
```

**Solution:**
1. Verify `.env` file exists:
   ```bash
   ls -la .env
   ```

2. Check API key is set:
   ```bash
   cat .env | grep OPENAI_API_KEY
   ```

3. Ensure no leading/trailing spaces:
   ```bash
   # .env should look like:
   OPENAI_API_KEY=sk-proj-abc123...
   ```

4. Restart the server after updating `.env`

#### **Problem: "Tesseract not found"**

**Symptom:**
```
pytesseract.pytesseract.TesseractNotFoundError: tesseract is not installed
```

**Solution:**

**macOS:**
```bash
brew install tesseract
```

**Ubuntu/Debian:**
```bash
sudo apt-get install tesseract-ocr
```

**Custom installation path:**
Add to `.env`:
```bash
TESSERACT_CMD=/usr/local/bin/tesseract
```

Verify installation:
```bash
tesseract --version
```

#### **Problem: "No PDF files found in data/ directory"**

**Symptom:**
When running `make ingest`:
```
Error: No PDF files found in data/ directory
```

**Solution:**
```bash
# Create data directory
mkdir -p data

# Copy PDFs
cp /path/to/your/pdfs/*.pdf data/

# Verify
ls -lh data/
```

#### **Problem: "Module 'faiss' has no attribute 'IndexFlatIP'"**

**Symptom:**
```
AttributeError: module 'faiss' has no attribute 'IndexFlatIP'
```

**Solution:**

Reinstall FAISS:
```bash
# Uninstall
uv remove faiss-cpu

# Reinstall
uv add faiss-cpu

# Or for GPU
uv add faiss-gpu
```

Verify import:
```python
python -c "import faiss; print(faiss.__version__)"
```

#### **Problem: "Cannot connect to API"**

**Symptom:**
```
Connection refused when calling http://localhost:8000
```

**Solution:**

1. Check if server is running:
   ```bash
   lsof -i :8000
   ```

2. Start the server:
   ```bash
   make serve
   ```

3. Check for port conflicts:
   ```bash
   # Use a different port
   uv run uvicorn app:app --reload --port 8001
   ```

4. Verify with curl:
   ```bash
   curl http://localhost:8000/
   ```

#### **Problem: "Judge always vetoes answers"**

**Symptom:**
Answers are always being retried with expanded k, slow response times.

**Solution:**

1. Check context quality - ensure documents are properly ingested:
   ```bash
   curl http://localhost:8000/ | jq '.corpus_size'
   ```

2. Increase initial k value:
   ```bash
   curl -X POST http://localhost:8000/ask \
     -H "Content-Type: application/json" \
     -d '{"question": "...", "k": 12}'  # Increased from 6
   ```

3. Adjust `RETRY_TOP_K` in `config.py`:
   ```python
   RETRY_TOP_K = 20  # Increased from 12
   ```

4. Temporarily disable judge for debugging (modify `agent.py`):
   ```python
   # Comment out judge verification
   # judge_result = Judge(context=ctx, answer=pred.answer)
   # ok = bool(judge_result.factually_correct)
   ok = True  # Temporary override
   ```

#### **Problem: "Empty extraction results"**

**Symptom:**
```json
{
  "extraction": {},
  "citations": []
}
```

**Solution:**

1. Verify documents are ingested:
   ```bash
   curl http://localhost:8000/ | jq
   ```

2. Use a more specific query:
   ```bash
   # Instead of generic "extract data"
   curl -X POST http://localhost:8000/extract \
     -d '{"schema_hint": {...}, "query": "find author names and publication date on first page"}'
   ```

3. Increase k for more context:
   ```bash
   curl -X POST http://localhost:8000/extract \
     -d '{"schema_hint": {...}, "query": "...", "k": 15}'
   ```

4. Check schema hint format:
   ```python
   # Ensure schema is valid JSON
   import json
   schema = {"field1": "", "field2": []}
   print(json.dumps(schema))  # Should not raise
   ```

#### **Problem: "Memory error with large PDFs"**

**Symptom:**
```
MemoryError: Unable to allocate array
```

**Solution:**

1. Process PDFs in smaller batches:
   ```bash
   # Instead of all at once
   curl -X POST http://localhost:8000/ingest \
     -d '{"paths": ["data/doc1.pdf"]}'
   
   curl -X POST http://localhost:8000/ingest \
     -d '{"paths": ["data/doc2.pdf"]}'
   ```

2. Reduce embedding batch size in `embed.py`:
   ```python
   embs = model.encode(
       texts,
       normalize_embeddings=True,
       batch_size=32,  # Reduced from 64
       show_progress_bar=False
   )
   ```

3. Use GPU FAISS for large corpora:
   ```bash
   uv remove faiss-cpu
   uv add faiss-gpu
   ```

### 7.2: Configuration Options

All configurable settings are in `config.py`:

```python
# API Keys
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# Paths
DATA_DIR = PROJECT_ROOT / "data"
SCHEMAS_DIR = PROJECT_ROOT / "schemas"

# Embedding Model
EMBEDDING_MODEL = "Alibaba-NLP/gte-base-en-v1.5"  # Change to other SentenceTransformer models
EMBEDDING_DIM = 768

# Retrieval Settings
DEFAULT_TOP_K = 6        # Initial retrieval count
RETRY_TOP_K = 12         # Expanded count on judge veto

# OCR Settings
OCR_DPI = 300            # Resolution for OCR rendering (higher = better quality, slower)
TESSERACT_CMD = None     # Custom Tesseract path

# DSPy Settings
DEFAULT_LM = "openai/gpt-4o-mini"  # Can change to: "openai/gpt-4", "anthropic/claude-3-5-sonnet-20241022"
REACT_MAX_ITERS = 10     # Max agent iterations before giving up

# FastAPI Settings
API_HOST = "0.0.0.0"     # Bind to all interfaces
API_PORT = 8000          # Server port
```

**Common configuration changes:**

**Use GPT-4 for better quality:**
```python
DEFAULT_LM = "openai/gpt-4o"
```

**Use Claude instead of OpenAI:**
```python
DEFAULT_LM = "anthropic/claude-3-5-sonnet-20241022"
# Also set ANTHROPIC_API_KEY in .env
```

**Increase retrieval for complex questions:**
```python
DEFAULT_TOP_K = 10
RETRY_TOP_K = 20
```

**Higher OCR quality:**
```python
OCR_DPI = 600  # Slower but better accuracy
```

### 7.3: Debugging Tips

**Enable verbose logging:**

```python
# Add to app.py
import logging
logging.basicConfig(level=logging.DEBUG)
```

**Inspect retrieval results:**

```python
# Add debugging to agent.py search tool
@dspy.tool
def search(query: str, k: int = 6) -> dict:
    snips, tables, ids = retrieve_fn(query, k)
    print(f"[DEBUG] Retrieved {len(snips)} text snips, {len(tables)} tables")
    for i, snip in enumerate(snips[:3]):  # Print first 3
        print(f"[DEBUG] Snip {i}: {snip[:100]}...")
    return {"snips": snips, "tables": tables, "ids": ids, "count": ...}
```

**Test individual components:**

```python
# Test embedding
from embed import embed_texts
vecs = embed_texts(["test document"])
print(f"Embedding shape: {vecs.shape}")

# Test PDF parsing
from ingest import parse_pdf
result = parse_pdf("data/sample.pdf")
print(f"Extracted {len(result['text_items'])} text items, {len(result['tables'])} tables")

# Test retrieval
from retrieval import Corpus
corpus = Corpus()
corpus.build_from_parsed([result])
text_snips, tables, ids = corpus.search("test query", k=3)
print(f"Search returned: {len(text_snips)} snips, {len(tables)} tables")
```

**Monitor API requests:**

```bash
# Watch server logs in real-time
make serve | tee server.log

# In another terminal
curl -X POST http://localhost:8000/ask -d '{"question": "test"}' -H "Content-Type: application/json"

# Check logs
tail -f server.log
```

### 7.4: Performance Optimization

**For large document collections:**

1. **Use GPU FAISS:**
   ```bash
   uv add faiss-gpu
   ```

2. **Implement approximate search (IVF index):**
   ```python
   # In vector_store.py, replace IndexFlatIP with IVF
   quantizer = faiss.IndexFlatIP(d)
   self.index = faiss.IndexIVFFlat(quantizer, d, nlist=100)
   # Train before adding vectors
   self.index.train(training_vectors)
   ```

3. **Batch API requests:**
   ```python
   # Instead of multiple individual calls
   questions = ["Q1", "Q2", "Q3"]
   results = [ask_question(q) for q in questions]
   ```

4. **Cache embeddings:**
   Embeddings are automatically cached in the vector store, but ensure you're not re-ingesting the same documents.

**For faster responses:**

1. **Reduce `DEFAULT_TOP_K`:**
   ```python
   DEFAULT_TOP_K = 3  # Faster but less context
   ```

2. **Use smaller LLM:**
   ```python
   DEFAULT_LM = "openai/gpt-3.5-turbo"  # Faster than gpt-4
   ```

3. **Disable judge verification (not recommended):**
   Modify RAGModule to skip judge step for speed (reduces accuracy).

---

## Appendix: Quick Reference

### Essential Commands

```bash
# Installation
make dev-install              # Install all dependencies

# Server
make serve                    # Start FastAPI server
make clean                    # Clean cache files

# Testing
make test                     # Run all tests
make lint                     # Type checking with mypy

# API Calls
curl http://localhost:8000/                                  # Health check
curl -X POST http://localhost:8000/ingest -d '{"paths":["data/doc.pdf"]}'  # Ingest
curl -X POST http://localhost:8000/ask -d '{"question":"What...?","k":6}'  # Ask
curl -X POST http://localhost:8000/extract -d '{"schema_hint":{...}}'      # Extract
```

### File Structure Quick Reference

```
dspy_ragx/
├── app.py              # FastAPI endpoints
├── agent.py            # ReAct agent with tools
├── modules.py          # DSPy signatures and predictors
├── adapters.py         # JSON adapters
├── retrieval.py        # Corpus management
├── vector_store.py     # FAISS vector index
├── embed.py            # Embedding generation
├── ingest.py           # PDF parsing
├── config.py           # Configuration settings
├── dspy_setup.py       # DSPy initialization
├── data/               # PDF storage (create this)
├── schemas/            # JSON schema examples
│   ├── research_paper.json
│   └── generic_facts.json
└── tests/              # Test suite
    ├── test_retrieval.py
    ├── test_json_extraction.py
    └── test_judge.py
```

### Configuration Quick Reference

| Setting | Location | Default | Description |
|---------|----------|---------|-------------|
| API Key | `.env` | - | `OPENAI_API_KEY=sk-...` |
| LLM Model | `config.py` | `openai/gpt-4o-mini` | Language model |
| Top K | `config.py` | `6` | Initial retrieval count |
| Retry K | `config.py` | `12` | Expanded retrieval on veto |
| OCR DPI | `config.py` | `300` | OCR resolution |
| Max Iterations | `config.py` | `10` | ReAct agent max steps |
| Server Port | `config.py` | `8000` | API port |
| Embedding Model | `config.py` | `Alibaba-NLP/gte-base-en-v1.5` | Embedding model |

---

## Next Steps

Now that you understand the system:

1. **Ingest your documents**: Place PDFs in `data/` and run ingestion
2. **Experiment with queries**: Try different question types and k values
3. **Create custom schemas**: Design schemas for your specific extraction needs
4. **Optimize prompts**: Use DSPy's optimization tools (BootstrapFewShot, MIPROv2)
5. **Scale up**: For production, consider GPU FAISS and approximate search
6. **Monitor performance**: Add logging and metrics for production deployments

For more information, see:
- [DSPy Documentation](https://dspy.ai/)
- [FAISS Wiki](https://github.com/facebookresearch/faiss/wiki)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)

---

**Tutorial Version**: 1.0  
**Last Updated**: October 2025  
**System Version**: DSPy RAG+Extract v0.1.0
