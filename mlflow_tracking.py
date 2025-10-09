"""Simplified MLFlow integration for experiment tracking."""
import os
import mlflow
from functools import wraps
import time

# MLFlow configuration
MLFLOW_ENABLE_TRACKING = os.getenv("MLFLOW_ENABLE_TRACKING", "false").lower() == "true"

# Initialize MLFlow if enabled
if MLFLOW_ENABLE_TRACKING:
    try:
        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow-server:5000"))
        mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME", "dspy-ragx"))
        print("✓ MLFlow tracking enabled")
    except Exception as e:
        print(f"⚠️  MLFlow initialization failed: {e}")
        MLFLOW_ENABLE_TRACKING = False


def log_query(func):
    """Log RAG queries to MLFlow."""
    @wraps(func)
    async def wrapper(*args, **kwargs):
        if not MLFLOW_ENABLE_TRACKING:
            return await func(*args, **kwargs)

        start_time = time.time()
        with mlflow.start_run(run_name="rag_query"):
            try:
                result = await func(*args, **kwargs)
                mlflow.log_metric("response_time", time.time() - start_time)
                if isinstance(result, dict) and "citations" in result:
                    mlflow.log_metric("citations_count", len(result["citations"]))
                return result
            except Exception as e:
                mlflow.log_param("error", str(e)[:200])
                raise
    return wrapper


def log_extraction(func):
    """Log structured extraction to MLFlow."""
    @wraps(func)
    async def wrapper(*args, **kwargs):
        if not MLFLOW_ENABLE_TRACKING:
            return await func(*args, **kwargs)

        start_time = time.time()
        with mlflow.start_run(run_name="extraction"):
            try:
                result = await func(*args, **kwargs)
                mlflow.log_metric("response_time", time.time() - start_time)
                return result
            except Exception as e:
                mlflow.log_param("error", str(e)[:200])
                raise
    return wrapper


def log_ingestion(func):
    """Log ingestion to MLFlow."""
    @wraps(func)
    async def wrapper(*args, **kwargs):
        if not MLFLOW_ENABLE_TRACKING:
            return await func(*args, **kwargs)

        start_time = time.time()
        with mlflow.start_run(run_name="ingestion"):
            try:
                result = await func(*args, **kwargs)
                mlflow.log_metric("ingestion_time", time.time() - start_time)
                if isinstance(result, dict) and "docs" in result:
                    mlflow.log_metric("docs_ingested", result["docs"])
                return result
            except Exception as e:
                mlflow.log_param("error", str(e)[:200])
                raise
    return wrapper