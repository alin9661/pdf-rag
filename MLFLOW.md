# MLFlow Integration Guide

Complete guide for using MLFlow experiment tracking with the DSPy RAG+Extract system.

---

## Table of Contents

1. [Overview](#overview)
2. [Quick Start](#quick-start)
3. [What Gets Tracked](#what-gets-tracked)
4. [Viewing Experiments](#viewing-experiments)
5. [Advanced Usage](#advanced-usage)
6. [DSPy Optimization Tracking](#dspy-optimization-tracking)
7. [Best Practices](#best-practices)
8. [Troubleshooting](#troubleshooting)

---

## Overview

MLFlow integration provides:
- **Experiment Tracking**: Track all queries, extractions, and ingestions
- **Performance Metrics**: Response times, citation counts, success rates
- **Model Versioning**: Track different LLM configurations
- **Comparison**: Compare runs across different parameters
- **Artifact Storage**: Store query results, schemas, and extractions
- **DSPy Optimization**: Track BootstrapFewShot and MIPROv2 results

### Architecture

```
┌─────────────────────────────────────────────────────────┐
│                  DSPy RAG+Extract API                   │
│                    (mlflow_tracking.py)                 │
└─────────────────┬──────────────────────────────────────┘
                  │
                  │ Tracks: queries, extractions,
                  │         ingestions, metrics
                  ▼
┌─────────────────────────────────────────────────────────┐
│                   MLFlow Server                         │
│                   (port 5000)                           │
└─────────────────┬──────────────────────────────────────┘
                  │
                  │ Stores metadata
                  ▼
┌─────────────────────────────────────────────────────────┐
│               PostgreSQL Database                        │
│              (mlflow-db container)                       │
└──────────────────────────────────────────────────────────┘
```

---

## Quick Start

### 1. Start MLFlow with Docker

```bash
# Start API + MLFlow
make docker-mlflow

# Or manually
docker-compose --profile mlflow up -d
```

This starts:
- **MLFlow Server** on http://localhost:5000
- **PostgreSQL** for metadata storage
- **DSPy RAG API** on http://localhost:8000

### 2. Enable Tracking

Edit your `.env` file:

```bash
# Enable MLFlow tracking
MLFLOW_ENABLE_TRACKING=true

# MLFlow server URL (default for Docker)
MLFLOW_TRACKING_URI=http://mlflow-server:5000

# Experiment name
MLFLOW_EXPERIMENT_NAME=dspy-ragx
```

### 3. Restart the API

```bash
docker-compose restart dspy-ragx-api
```

### 4. Run Some Queries

```bash
# Ingest a document
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"paths": ["data/sample.pdf"]}'

# Ask questions
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is this document about?", "k": 6}'

# Extract structured data
curl -X POST http://localhost:8000/extract \
  -H "Content-Type: application/json" \
  -d '{
    "schema_hint": {"title": "", "authors": []},
    "query": "extract metadata",
    "k": 6
  }'
```

### 5. View in MLFlow UI

Open http://localhost:5000 in your browser to see:
- All runs organized by experiment
- Metrics, parameters, and artifacts
- Comparison charts and tables

---

## What Gets Tracked

### RAG Query Tracking (`/ask` endpoint)

**Parameters Logged:**
- `question`: User's question (truncated to 100 chars)
- `k`: Number of retrieval results
- `model`: LLM model used (e.g., `openai/gpt-4o-mini`)

**Metrics Logged:**
- `response_time_seconds`: Total query processing time
- `citations_count`: Number of source citations
- `success`: 1 for success, 0 for failure

**Artifacts Logged:**
- `answer.txt`: Generated answer
- `citations.txt`: List of source citations

### Extraction Tracking (`/extract` endpoint)

**Parameters Logged:**
- `query`: Extraction query
- `k`: Number of retrieval results
- `model`: LLM model used
- `schema_hint.json`: JSON schema structure

**Metrics Logged:**
- `response_time_seconds`: Extraction processing time
- `extracted_fields`: Number of fields extracted
- `citations_count`: Number of source citations
- `success`: 1 for success, 0 for failure

**Artifacts Logged:**
- `extraction.json`: Extracted structured data
- `schema_hint.json`: Schema used for extraction

### Ingestion Tracking (`/ingest` endpoint)

**Parameters Logged:**
- `num_pdfs`: Number of PDFs processed
- `pdf_paths.txt`: List of PDF file paths

**Metrics Logged:**
- `processing_time_seconds`: Total ingestion time
- `indexed_items`: Number of chunks/tables indexed
- `docs_processed`: Number of documents successfully processed
- `success`: 1 for success, 0 for failure

### Retrieval Metrics

Tracks vector search performance:
- `query`: Search query
- `k`: Requested results
- `results_count`: Actual results returned
- `search_time_seconds`: Search duration
- `recall_rate`: results_count / k

### Judge Verification

Tracks judge verification decisions:
- `context_length`: Length of context used
- `answer_length`: Length of answer verified
- `is_correct`: 1 if approved, 0 if vetoed
- `judge_reasoning.txt`: Judge's reasoning

---

## Viewing Experiments

### MLFlow UI Navigation

**Main Dashboard:**
- http://localhost:5000/

**Experiments View:**
1. Select "dspy-ragx" experiment (or your custom name)
2. See all runs with key metrics
3. Filter by parameters or metrics

**Run Details:**
1. Click any run to see full details
2. View all parameters, metrics, and artifacts
3. Compare multiple runs side-by-side

### Comparing Runs

1. **Select multiple runs** (checkbox on left)
2. Click **"Compare"** button
3. View side-by-side comparison:
   - Parameter differences
   - Metric charts
   - Performance trends

### Filtering Runs

Use the filter bar to find specific runs:

```
# Find successful runs
metrics.success = 1

# Find slow queries
metrics.response_time_seconds > 5

# Find runs with specific model
params.model = "openai/gpt-4o-mini"

# Find runs with many citations
metrics.citations_count >= 5
```

---

## Advanced Usage

### Custom Tracking in Code

Use the `MLFlowTracker` context manager:

```python
from mlflow_tracking import MLFlowTracker

def my_custom_function():
    with MLFlowTracker("custom_operation") as tracker:
        # Your code here
        tracker.log_param("input_size", 100)
        tracker.log_metric("accuracy", 0.95)
        tracker.log_text("results here", "output.txt")
```

### Tracking Model Configuration

Log system configuration at startup:

```python
from mlflow_tracking import log_model_params
from config import DEFAULT_LM, DEFAULT_TOP_K, RETRY_TOP_K

log_model_params({
    "model": DEFAULT_LM,
    "default_top_k": DEFAULT_TOP_K,
    "retry_top_k": RETRY_TOP_K,
    "embedding_model": "Alibaba-NLP/gte-base-en-v1.5"
})
```

### Creating Custom Experiments

```python
from mlflow_tracking import start_experiment

# Start a new experiment for testing
start_experiment("testing-gpt4")

# All subsequent runs will be logged to this experiment
```

### Tagging Runs

Add tags to organize runs:

```python
import mlflow

with mlflow.start_run(run_name="production_query"):
    mlflow.set_tag("environment", "production")
    mlflow.set_tag("version", "v1.0")
    mlflow.set_tag("user", "data_scientist")
    # ... your code
```

---

## DSPy Optimization Tracking

Track DSPy optimization experiments:

### BootstrapFewShot Example

```python
import dspy
from dspy.teleprompt import BootstrapFewShot
from modules import RAGModule
from mlflow_tracking import log_dspy_optimization

# Create training data
trainset = [
    dspy.Example(question="...", answer="...").with_inputs("question"),
    # ... more examples
]

# Define metric
def accuracy_metric(example, pred, trace=None):
    return example.answer == pred.answer

# Optimize
optimizer = BootstrapFewShot(metric=accuracy_metric, max_bootstrapped_demos=3)
compiled_rag = optimizer.compile(RAGModule(retrieve_fn), trainset=trainset)

# Log to MLFlow
log_dspy_optimization(
    optimizer_name="BootstrapFewShot",
    trainset_size=len(trainset),
    valset_size=0,
    metric_name="accuracy",
    initial_score=0.65,
    final_score=0.87,
    num_trials=10,
    best_params={"max_bootstrapped_demos": 3}
)
```

### MIPROv2 Example

```python
from dspy.teleprompt import MIPROv2
from mlflow_tracking import log_dspy_optimization

# Create datasets
trainset = [...]
valset = [...]

# Optimize with MIPROv2
mipro = MIPROv2(metric=accuracy_metric, num_candidates=10)
optimized_rag = mipro.compile(
    RAGModule(retrieve_fn),
    trainset=trainset,
    valset=valset
)

# Log optimization results
log_dspy_optimization(
    optimizer_name="MIPROv2",
    trainset_size=len(trainset),
    valset_size=len(valset),
    metric_name="accuracy",
    initial_score=0.65,
    final_score=0.92,
    num_trials=50,
    best_params={
        "num_candidates": 10,
        "prompt_template": "optimized_template"
    }
)
```

---

## Best Practices

### 1. Organize Experiments

Use separate experiments for different purposes:

```python
# Development
start_experiment("dspy-ragx-dev")

# Testing different models
start_experiment("model-comparison-gpt4-vs-claude")

# Production
start_experiment("dspy-ragx-production")

# Optimization runs
start_experiment("dspy-optimization-2024")
```

### 2. Tag Runs Consistently

```python
mlflow.set_tag("environment", "dev|staging|prod")
mlflow.set_tag("model_version", "v1.2.3")
mlflow.set_tag("data_version", "2024-10")
mlflow.set_tag("purpose", "baseline|experiment|production")
```

### 3. Track Important Metrics

Focus on metrics that matter:
- **Response time**: User experience
- **Citation count**: Answer quality/grounding
- **Success rate**: System reliability
- **Retrieval recall**: Search effectiveness

### 4. Use Descriptive Run Names

```python
# Good
run_name = f"query_{model_name}_k{k}_{timestamp}"

# Better
run_name = f"prod_gpt4_k6_medical_docs_{timestamp}"
```

### 5. Archive Old Experiments

```python
# Mark experiments as archived when no longer active
mlflow.set_experiment_tag("archived", "true")
```

### 6. Compare Baseline to Experiments

Always establish a baseline:
1. Run baseline with default parameters
2. Tag as "baseline"
3. Compare all experiments to this baseline

### 7. Document Experiment Goals

```python
mlflow.set_tag("goal", "Test impact of k=12 on answer quality")
mlflow.set_tag("hypothesis", "Higher k improves citation diversity")
```

---

## Troubleshooting

### Issue: "Cannot connect to MLFlow server"

**Check if MLFlow is running:**
```bash
docker-compose ps mlflow-server
```

**Check MLFlow logs:**
```bash
docker-compose logs mlflow-server
```

**Verify tracking URI:**
```bash
echo $MLFLOW_TRACKING_URI
# Should be: http://mlflow-server:5000
```

### Issue: "Database connection failed"

**Check PostgreSQL:**
```bash
docker-compose ps mlflow-db
docker-compose logs mlflow-db
```

**Verify database credentials:**
Check `MLFLOW_DB_PASSWORD` in `.env` matches the connection string.

### Issue: "Tracking not working"

**Verify tracking is enabled:**
```bash
# Check .env
cat .env | grep MLFLOW_ENABLE_TRACKING
# Should be: MLFLOW_ENABLE_TRACKING=true
```

**Check API status:**
```bash
curl http://localhost:8000/mlflow/status
```

**Expected response:**
```json
{
  "mlflow_enabled": true,
  "tracking_uri": "http://mlflow-server:5000"
}
```

### Issue: "Runs not appearing in UI"

**Verify experiment name:**
```bash
# Check what experiment is being used
docker-compose exec dspy-ragx-api env | grep MLFLOW_EXPERIMENT_NAME
```

**Check UI filters:**
- In MLFlow UI, ensure you're viewing the correct experiment
- Clear any active filters
- Refresh the page

### Issue: "Artifacts not saved"

**Check artifact storage:**
```bash
docker-compose exec mlflow-server ls -la /mlflow/artifacts
```

**Verify volume mount:**
```bash
docker volume inspect dspy_ragx_mlflow-artifacts
```

### Issue: "Slow tracking performance"

**Optimize tracking:**

1. Reduce artifact size:
   ```python
   # Don't log huge texts
   mlflow.log_text(text[:1000], "truncated_output.txt")
   ```

2. Batch operations:
   ```python
   # Log multiple params at once
   mlflow.log_params({
       "param1": value1,
       "param2": value2,
       "param3": value3
   })
   ```

3. Disable tracking for high-frequency operations

---

## Production Considerations

### 1. Security

**Enable authentication:**
```yaml
# docker-compose.yaml
mlflow-server:
  environment:
    - MLFLOW_TRACKING_USERNAME=admin
    - MLFLOW_TRACKING_PASSWORD=${MLFLOW_PASSWORD}
```

**Use HTTPS:**
Configure Nginx to proxy MLFlow with SSL.

### 2. Backup

**Backup PostgreSQL database:**
```bash
docker-compose exec mlflow-db pg_dump -U mlflow mlflow > mlflow_backup.sql
```

**Backup artifacts:**
```bash
docker cp dspy-ragx-mlflow:/mlflow/artifacts ./mlflow_artifacts_backup
```

### 3. Scaling

For production scale:

1. **Use external PostgreSQL:**
   - Managed database (AWS RDS, Cloud SQL, etc.)
   - Better performance and reliability

2. **Use S3/cloud storage for artifacts:**
   ```python
   MLFLOW_ARTIFACT_ROOT=s3://my-bucket/mlflow-artifacts
   ```

3. **Deploy MLFlow separately:**
   - Dedicated server with more resources
   - Separate scaling from API

### 4. Monitoring

Monitor MLFlow itself:
- Database size growth
- Artifact storage usage
- API response times
- Connection pool exhaustion

---

## API Reference

### Decorators

**`@log_query`** - Track RAG queries
**`@log_extraction`** - Track extractions
**`@log_ingestion`** - Track PDF ingestion

### Functions

**`log_retrieval_metrics()`** - Log search metrics
**`log_judge_decision()`** - Log judge verification
**`log_model_params()`** - Log configuration
**`start_experiment()`** - Create new experiment
**`log_dspy_optimization()`** - Log optimization results

### Context Manager

**`MLFlowTracker`** - Custom tracking context

---

## Next Steps

1. **Start tracking**: Enable MLFlow and run some queries
2. **Experiment**: Try different parameters and compare results
3. **Optimize**: Use tracking data to improve performance
4. **Monitor**: Set up production tracking and alerting
5. **Scale**: Move to cloud storage and managed database

For more information:
- [MLFlow Documentation](https://mlflow.org/docs/latest/index.html)
- [MLFlow Tracking](https://mlflow.org/docs/latest/tracking.html)
- [DSPy Documentation](https://dspy.ai/)

---

**Document Version**: 1.0  
**Last Updated**: October 2025
