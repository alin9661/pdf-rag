# MLFlow Integration Summary

## What Was Added

### 1. Docker Services

Added to `docker-compose.yaml`:

**`mlflow-db`** - PostgreSQL database for MLFlow metadata
- Image: `postgres:15-alpine`
- Port: Internal (5432)
- Volume: `mlflow-db-data`
- Profile: `mlflow`

**`mlflow-server`** - MLFlow tracking server
- Image: `ghcr.io/mlflow/mlflow:v2.9.2`
- Port: `5000`
- Volume: `mlflow-artifacts`
- Profile: `mlflow`
- Web UI: http://localhost:5000

### 2. Python Integration

**New file: `mlflow_tracking.py`**
- Decorators for automatic tracking: `@log_query`, `@log_extraction`, `@log_ingestion`
- Helper functions: `log_retrieval_metrics()`, `log_judge_decision()`, `log_dspy_optimization()`
- Context manager: `MLFlowTracker` for custom tracking
- Automatic tracking of: response times, citation counts, success rates, parameters

**Updated: `app.py`**
- Added MLFlow decorators to API endpoints
- New endpoint: `/mlflow/status` to check tracking status
- Imports MLFlow tracking functions

**Updated: `Dockerfile`**
- Added `mlflow` and `psycopg2-binary` dependencies

### 3. Configuration

**Updated: `.env.docker`**
Added MLFlow configuration options:
```bash
MLFLOW_ENABLE_TRACKING=true|false
MLFLOW_TRACKING_URI=http://mlflow-server:5000
MLFLOW_EXPERIMENT_NAME=dspy-ragx
MLFLOW_DB_PASSWORD=mlflow123
```

**Updated: `docker-compose.yaml`**
Added MLFlow environment variables to API service:
```yaml
- MLFLOW_TRACKING_URI=${MLFLOW_TRACKING_URI:-http://mlflow-server:5000}
- MLFLOW_ENABLE_TRACKING=${MLFLOW_ENABLE_TRACKING:-false}
```

### 4. Make Commands

**Updated: `Makefile`**

New command:
```bash
make docker-mlflow  # Start with MLFlow
```

Updated commands:
```bash
make docker-full    # Now includes MLFlow
make docker-clean   # Now cleans MLFlow volumes
```

### 5. Documentation

**New file: `MLFLOW.md`**
Complete MLFlow integration guide with:
- Quick start guide
- What gets tracked
- Viewing experiments
- Advanced usage
- DSPy optimization tracking
- Best practices
- Troubleshooting

**Updated: `README.md`**
- Added MLFlow to features list
- Added MLFLOW.md to documentation section

**Updated: `DOCKER.md`**
- Added MLFlow profile documentation
- Added MLFlow service URLs

---

## Quick Start

### 1. Start MLFlow

```bash
make docker-mlflow
```

### 2. Enable Tracking

Edit `.env`:
```bash
MLFLOW_ENABLE_TRACKING=true
```

Restart API:
```bash
docker-compose restart dspy-ragx-api
```

### 3. Access MLFlow UI

Open http://localhost:5000

### 4. Run Some Queries

```bash
# All API calls are now tracked automatically
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is this about?", "k": 6}'
```

### 5. View Experiments

Go to MLFlow UI and see:
- All runs with metrics
- Response times
- Citation counts
- Success rates
- Full query/answer artifacts

---

## What Gets Tracked Automatically

### Every Query (`/ask`)
- Question text
- Model used (GPT-4o-mini, etc.)
- Number of retrieval results (k)
- Response time
- Citation count
- Answer text (saved as artifact)
- Success/failure status

### Every Extraction (`/extract`)
- Schema structure
- Query text
- Model used
- Response time
- Number of fields extracted
- Extracted data (saved as JSON artifact)
- Success/failure status

### Every Ingestion (`/ingest`)
- Number of PDFs
- PDF file paths
- Processing time
- Number of items indexed
- Success/failure status

### Retrieval Operations
- Search query
- Number of results requested
- Number of results returned
- Search time
- Recall rate

### Judge Decisions
- Context length
- Answer length
- Approved/vetoed decision
- Judge reasoning

---

## Advanced Features

### DSPy Optimization Tracking

Track BootstrapFewShot and MIPROv2 optimization:

```python
from mlflow_tracking import log_dspy_optimization

log_dspy_optimization(
    optimizer_name="BootstrapFewShot",
    trainset_size=100,
    valset_size=20,
    metric_name="accuracy",
    initial_score=0.65,
    final_score=0.92,
    num_trials=50,
    best_params={"max_demos": 5}
)
```

### Custom Tracking

```python
from mlflow_tracking import MLFlowTracker

with MLFlowTracker("my_operation") as tracker:
    tracker.log_param("input_size", 100)
    tracker.log_metric("accuracy", 0.95)
    tracker.log_text("results", "output.txt")
```

---

## Benefits

1. **Experiment Management**: Track all experiments in one place
2. **Performance Monitoring**: See response times and success rates
3. **Model Comparison**: Compare different LLMs and parameters
4. **Reproducibility**: Record all parameters and configurations
5. **Debugging**: Understand what went wrong with failed queries
6. **Optimization**: Track DSPy optimization results
7. **Production Monitoring**: Monitor live system performance

---

## Architecture

```
┌─────────────────────────────────────────┐
│   FastAPI App (port 8000)              │
│   - Decorators track endpoints          │
│   - Logs params, metrics, artifacts     │
└──────────────┬──────────────────────────┘
               │
               │ HTTP API calls
               ▼
┌─────────────────────────────────────────┐
│   MLFlow Server (port 5000)            │
│   - Receives tracking data              │
│   - Stores in PostgreSQL                │
│   - Serves Web UI                       │
└──────────────┬──────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────┐
│   PostgreSQL Database                   │
│   - Experiments, runs, metrics          │
│   - Parameters, tags                    │
└─────────────────────────────────────────┘

┌─────────────────────────────────────────┐
│   Artifact Storage (volume)             │
│   - Answer texts                        │
│   - Extraction JSON                     │
│   - Schema hints                        │
└─────────────────────────────────────────┘
```

---

## Next Steps

1. **Read [MLFLOW.md](MLFLOW.md)** for complete documentation
2. **Start tracking** your experiments
3. **Compare** different models and parameters
4. **Optimize** using DSPy with tracking
5. **Monitor** production performance

---

## File Changes Summary

| File | Status | Description |
|------|--------|-------------|
| `mlflow_tracking.py` | ✨ New | MLFlow integration module |
| `MLFLOW.md` | ✨ New | Complete MLFlow guide |
| `docker-compose.yaml` | ✏️ Modified | Added MLFlow services |
| `app.py` | ✏️ Modified | Added tracking decorators |
| `Dockerfile` | ✏️ Modified | Added MLFlow dependencies |
| `.env.docker` | ✏️ Modified | Added MLFlow config |
| `Makefile` | ✏️ Modified | Added MLFlow commands |
| `README.md` | ✏️ Modified | Added MLFlow docs link |
| `DOCKER.md` | ✏️ Modified | Added MLFlow profile docs |

---

**Integration Version**: 1.0  
**Date**: October 2025
