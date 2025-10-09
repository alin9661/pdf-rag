"""FastAPI application for DSPy RAG+Extract system."""
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import json
import logging
import time
from pathlib import Path

# Import core modules
from ingest import parse_pdf
from retrieval import Corpus
from agent import AgentWrapper
import dspy_setup  # Initialize DSPy configuration
from config import DEFAULT_TOP_K
from logging_config import setup_logging

# Import MLFlow tracking
from mlflow_tracking import (
    log_query,
    log_extraction,
    log_ingestion,
    MLFLOW_ENABLE_TRACKING
)

# Setup logging
logger = setup_logging()

# Initialize FastAPI app
app = FastAPI(
    title="DSPy RAG+Extract",
    description="Production-ready RAG system with PDF ingestion, retrieval, and structured extraction",
    version="0.1.0"
)

# Add CORS middleware for production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure properly for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Add request logging middleware
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time

    logger.info(
        f"{request.method} {request.url.path} - "
        f"Status: {response.status_code} - "
        f"Time: {process_time:.3f}s"
    )
    return response

# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Global exception: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "type": "internal_error"}
    )

# Global state
CORPUS = Corpus()
AGENT: Optional[AgentWrapper] = None


# Request/Response Models
class IngestRequest(BaseModel):
    """Request model for PDF ingestion."""
    paths: List[str] = Field(..., description="List of PDF file paths to ingest")


class IngestResponse(BaseModel):
    """Response model for ingestion."""
    status: str
    docs: int
    indexed_items: int


class AskRequest(BaseModel):
    """Request model for question answering."""
    question: str = Field(..., description="Question to answer")
    k: Optional[int] = Field(DEFAULT_TOP_K, description="Number of retrieval results")


class AskResponse(BaseModel):
    """Response model for question answering."""
    answer: str
    citations: List[str]


class ExtractRequest(BaseModel):
    """Request model for structured extraction."""
    schema_hint: Dict[str, Any] | str = Field(..., description="JSON schema or structure hint")
    query: Optional[str] = Field(None, description="Optional query to guide retrieval")
    k: Optional[int] = Field(DEFAULT_TOP_K, description="Number of retrieval results")


class ExtractResponse(BaseModel):
    """Response model for extraction."""
    extraction: Dict[str, Any]
    citations: List[str]


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str
    corpus_size: int
    agent_ready: bool
    mlflow_enabled: bool
    version: str


# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize the agent on startup."""
    global AGENT
    
    def _retrieve(q: str, k: int):
        """Retrieval bridge function."""
        return CORPUS.search(q, k)

    AGENT = AgentWrapper(_retrieve)
    print("✓ DSPy RAG+Extract system initialized")


# API Endpoints
@app.get("/", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="ok",
        corpus_size=CORPUS.size(),
        agent_ready=AGENT is not None,
        mlflow_enabled=MLFLOW_ENABLE_TRACKING,
        version="0.1.0"
    )

@app.get("/health")
async def health():
    """Kubernetes-style health check."""
    if AGENT is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    return {"status": "healthy"}

@app.get("/ready")
async def readiness():
    """Kubernetes-style readiness check."""
    if AGENT is None or CORPUS.size() == 0:
        raise HTTPException(status_code=503, detail="Service not ready")
    return {"status": "ready"}


@app.get("/mlflow/status")
async def mlflow_status():
    """Check MLFlow tracking status."""
    return {
        "mlflow_enabled": MLFLOW_ENABLE_TRACKING,
        "tracking_uri": "http://mlflow-server:5000" if MLFLOW_ENABLE_TRACKING else None
    }


@app.post("/ingest", response_model=IngestResponse)
@log_ingestion
async def ingest(req: IngestRequest):
    """
    Ingest PDF documents into the corpus.
    
    Parses PDFs (text + tables + OCR), embeds content, and indexes in vector store.
    """
    if not req.paths:
        raise HTTPException(status_code=400, detail="No paths provided")
    
    # Validate paths exist
    for path in req.paths:
        if not Path(path).exists():
            raise HTTPException(status_code=404, detail=f"File not found: {path}")
    
    try:
        # Parse PDFs
        parsed_docs = []
        for path in req.paths:
            print(f"Parsing {path}...")
            parsed = parse_pdf(path)
            parsed_docs.append(parsed)
        
        # Build corpus
        CORPUS.build_from_parsed(parsed_docs)
        
        return IngestResponse(
            status="ok",
            docs=len(req.paths),
            indexed_items=CORPUS.size()
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")


@app.post("/ask", response_model=AskResponse)
@log_query
async def ask(req: AskRequest):
    """
    Answer a question using RAG.
    
    Retrieves relevant context and generates an answer with citations.
    """
    if not AGENT:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    
    if CORPUS.size() == 0:
        raise HTTPException(status_code=400, detail="No documents ingested. Use /ingest first.")
    
    try:
        result = AGENT.ask(req.question, k=req.k)
        return AskResponse(
            answer=result["answer"],
            citations=result["citations"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Question answering failed: {str(e)}")


@app.post("/extract", response_model=ExtractResponse)
@log_extraction
async def extract(req: ExtractRequest):
    """
    Extract structured data according to schema.
    
    Retrieves relevant context and extracts structured JSON data.
    """
    if not AGENT:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    
    if CORPUS.size() == 0:
        raise HTTPException(status_code=400, detail="No documents ingested. Use /ingest first.")
    
    try:
        query = req.query or "extract structured data"
        result = AGENT.extract(req.schema_hint, query=query, k=req.k)
        
        return ExtractResponse(
            extraction=result["extraction"],
            citations=result["citations"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Extraction failed: {str(e)}")


# Run with: uvicorn app:app --reload
if __name__ == "__main__":
    import uvicorn
    from config import API_HOST, API_PORT
    uvicorn.run(app, host=API_HOST, port=API_PORT)