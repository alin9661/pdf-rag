# DSPy RAG+Extract Complete System Architecture

## Overview with MLFlow Integration

```
┌────────────────────────────────────────────────────────────────────────┐
│                           User / API Client                            │
└────────────────────────┬───────────────────────────────────────────────┘
                         │
                         │ HTTP Requests
                         ▼
┌────────────────────────────────────────────────────────────────────────┐
│                    Nginx Reverse Proxy (Optional)                      │
│                         Port 80/443                                    │
│  - Rate limiting                                                       │
│  - SSL termination                                                     │
│  - Load balancing                                                      │
└────────────────────────┬───────────────────────────────────────────────┘
                         │
                         ▼
┌────────────────────────────────────────────────────────────────────────┐
│                    FastAPI Application (Port 8000)                     │
│  ┌──────────────────────────────────────────────────────────────────┐ │
│  │  API Endpoints:                                                   │ │
│  │  • POST /ingest  → @log_ingestion                               │ │
│  │  • POST /ask     → @log_query                                   │ │
│  │  • POST /extract → @log_extraction                              │ │
│  │  • GET  /        → Health check                                 │ │
│  │  • GET  /mlflow/status → MLFlow status                          │ │
│  └──────────────────────────────────────────────────────────────────┘ │
│                                                                          │
│  ┌──────────────────────────────────────────────────────────────────┐ │
│  │  AgentWrapper (agent.py)                                         │ │
│  │  ┌────────────────────────────────────────────────────────────┐ │ │
│  │  │  DSPy ReAct Agent                                          │ │ │
│  │  │  • search()  - Query vector store                         │ │ │
│  │  │  • answer()  - RAG with judge verification                │ │ │
│  │  │  • extract() - Structured JSON extraction                 │ │ │
│  │  └────────────────────────────────────────────────────────────┘ │ │
│  └──────────────────────────────────────────────────────────────────┘ │
└────────┬──────────────────────┬──────────────────────┬─────────────────┘
         │                      │                      │
         │                      │                      │ Track all operations
         ▼                      ▼                      ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────────────┐
│  Retrieval      │    │  DSPy Modules   │    │  MLFlow Tracking        │
│  (retrieval.py) │    │  (modules.py)   │    │  (mlflow_tracking.py)   │
│                 │    │                 │    │                         │
│  • Corpus       │    │  • Answerer     │    │  • Log queries          │
│  • search()     │    │  • Extractor    │    │  • Log extractions      │
└────────┬────────┘    │  • Judge        │    │  • Log ingestions       │
         │             │  • RAGModule    │    │  • Log metrics          │
         │             └─────────────────┘    │  • Store artifacts      │
         ▼                                    └───────────┬─────────────┘
┌─────────────────┐                                      │
│  Vector Store   │          ┌─────────────────┐        │
│  (vector_store) │◄─────────┤  Embedding      │        │
│                 │          │  (embed.py)     │        │
│  • FAISS Index  │          │                 │        │
│  • IndexFlatIP  │          │  • gte-base-v1.5│        │
│  • Payloads     │          │  • 768 dims     │        │
└─────────────────┘          └─────────────────┘        │
         ▲                            ▲                  │
         │                            │                  │
         │ Index embeddings           │ Generate         │ HTTP tracking
         │                            │ embeddings       │ API calls
         │                            │                  │
┌────────┴──────────┐                │                  │
│  PDF Ingestion    │                │                  ▼
│  (ingest.py)      │                │         ┌─────────────────────────┐
│                   │                │         │  MLFlow Server          │
│  • PyMuPDF (text) │────────────────┘         │  (Port 5000)           │
│  • Camelot (table)│                          │                         │
│  • Tesseract (OCR)│                          │  • Web UI               │
└───────────────────┘                          │  • API endpoints        │
         ▲                                     │  • Artifact serving     │
         │                                     └────────┬────────────────┘
         │ Read PDFs                                    │
         │                                              │ Store metadata
┌────────┴──────────┐                                  ▼
│  Data Directory   │                          ┌─────────────────────────┐
│  (./data/)        │                          │  PostgreSQL Database    │
│                   │                          │  (mlflow-db)           │
│  • PDF files      │                          │                         │
└───────────────────┘                          │  • Experiments          │
                                               │  • Runs                 │
                                               │  • Metrics              │
                                               │  • Parameters           │
                                               └─────────────────────────┘

┌────────────────────────────────────────────────────────────────────────┐
│                        Optional Services                               │
│                                                                         │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐                │
│  │   Redis      │  │  Prometheus  │  │   Grafana    │                │
│  │   (Cache)    │  │  (Metrics)   │  │  (Visualize) │                │
│  │  Port 6379   │  │  Port 9090   │  │  Port 3000   │                │
│  └──────────────┘  └──────────────┘  └──────────────┘                │
└────────────────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────────────────┐
│                        External Services                               │
│                                                                         │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐                │
│  │   OpenAI     │  │  Anthropic   │  │    Alibaba   │                │
│  │   (LLM)      │  │    (LLM)     │  │  (Embedding) │                │
│  │   GPT-4      │  │    Claude    │  │  gte-base    │                │
│  └──────────────┘  └──────────────┘  └──────────────┘                │
└────────────────────────────────────────────────────────────────────────┘
```

## Component Details

### Core Application Layer
- **FastAPI**: REST API server with automatic OpenAPI docs
- **AgentWrapper**: DSPy ReAct agent orchestration
- **Retrieval**: Corpus management and vector search
- **Vector Store**: FAISS-based similarity search

### Data Processing Layer
- **PDF Ingestion**: Multi-strategy parsing (PyMuPDF, Camelot, Tesseract)
- **Embedding**: Alibaba-NLP/gte-base-en-v1.5 (768-dim)
- **Chunking**: Text blocks and table extraction

### AI/ML Layer
- **DSPy Modules**: Answerer, Extractor, Judge
- **LLM Integration**: OpenAI GPT-4o-mini (configurable)
- **Adapters**: JSONAdapter for structured output

### Tracking & Monitoring Layer
- **MLFlow**: Experiment tracking and model versioning
- **PostgreSQL**: MLFlow metadata storage
- **Prometheus**: Metrics collection (optional)
- **Grafana**: Metrics visualization (optional)

### Infrastructure Layer
- **Docker**: Container orchestration
- **Nginx**: Reverse proxy and load balancing (optional)
- **Redis**: Caching layer (optional)

## Data Flow Example

### Query Flow with MLFlow Tracking

```
1. User → POST /ask {"question": "What is X?", "k": 6}
   
2. API → MLFlow: Start run "rag_query"
         Log params: question, k, model
   
3. AgentWrapper → ReAct Agent
   THINK: Need to search
   
4. search() → Retrieval.search()
            → Vector Store FAISS search
            → Returns top 6 chunks
   MLFlow: Log retrieval metrics
   
5. answer() → Build context from chunks
            → Answerer (DSPy + GPT-4o-mini)
            → Generate answer
   
6. Judge → Verify answer against context
         → If veto: retry with k=12
   MLFlow: Log judge decision
   
7. AgentWrapper → Return answer + citations
   
8. API → MLFlow: Log metrics (response_time, citations_count)
         Save artifacts (answer.txt, citations.txt)
         End run
   
9. Response → User: {"answer": "...", "citations": [...]}

10. MLFlow UI → User can view all metrics and artifacts
```

## Docker Compose Profiles

| Profile | Services | Use Case |
|---------|----------|----------|
| **default** | API only | Development, testing |
| **production** | API + Nginx | Production deployment |
| **with-cache** | API + Redis | Performance optimization |
| **monitoring** | API + Prometheus + Grafana | Metrics and monitoring |
| **mlflow** | API + MLFlow + PostgreSQL | Experiment tracking |
| **full** | All services | Complete production stack |

## Ports Reference

| Service | Port | Protocol | Access |
|---------|------|----------|--------|
| FastAPI | 8000 | HTTP | API, Docs |
| Nginx | 80/443 | HTTP/HTTPS | Reverse proxy |
| Redis | 6379 | Redis | Cache |
| Prometheus | 9090 | HTTP | Metrics UI |
| Grafana | 3000 | HTTP | Visualization |
| MLFlow | 5000 | HTTP | Tracking UI |
| PostgreSQL | 5432 | PostgreSQL | MLFlow DB |

## Volume Mounts

| Volume | Purpose | Path |
|--------|---------|------|
| `./data` | PDF storage | `/app/data` |
| `./schemas` | JSON schemas | `/app/schemas` |
| `redis-data` | Redis persistence | `/data` |
| `prometheus-data` | Prometheus TSDB | `/prometheus` |
| `grafana-data` | Grafana dashboards | `/var/lib/grafana` |
| `mlflow-db-data` | PostgreSQL data | `/var/lib/postgresql/data` |
| `mlflow-artifacts` | MLFlow artifacts | `/mlflow/artifacts` |

---

**System Version**: 1.0 with MLFlow  
**Last Updated**: October 2025
