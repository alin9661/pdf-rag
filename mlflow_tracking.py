"""MLFlow integration for experiment tracking and model monitoring."""
import os
import mlflow
from typing import Dict, Any, Optional
from functools import wraps
import time
from config import DEFAULT_LM

# MLFlow configuration
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow-server:5000")
MLFLOW_ENABLE_TRACKING = os.getenv("MLFLOW_ENABLE_TRACKING", "false").lower() == "true"
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "dspy-ragx")

# Initialize MLFlow if enabled
if MLFLOW_ENABLE_TRACKING:
    try:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
        print(f"✓ MLFlow tracking enabled: {MLFLOW_TRACKING_URI}")
    except Exception as e:
        print(f"⚠️  MLFlow initialization failed: {e}")
        MLFLOW_ENABLE_TRACKING = False


def log_query(func):
    """
    Decorator to log RAG queries to MLFlow.
    
    Tracks:
    - Question and answer
    - Retrieval parameters (k)
    - Response time
    - Citations count
    - LLM model used
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        if not MLFLOW_ENABLE_TRACKING:
            return func(*args, **kwargs)
        
        start_time = time.time()
        
        with mlflow.start_run(run_name="rag_query"):
            try:
                # Log input parameters
                if args:
                    mlflow.log_param("question", str(args[0])[:100])  # Truncate long questions
                if "k" in kwargs:
                    mlflow.log_param("k", kwargs["k"])
                
                mlflow.log_param("model", DEFAULT_LM)
                
                # Execute function
                result = func(*args, **kwargs)
                
                # Log output metrics
                duration = time.time() - start_time
                mlflow.log_metric("response_time_seconds", duration)
                
                if isinstance(result, dict):
                    if "answer" in result:
                        mlflow.log_text(result["answer"], "answer.txt")
                    if "citations" in result:
                        mlflow.log_metric("citations_count", len(result["citations"]))
                        mlflow.log_text("\n".join(result["citations"]), "citations.txt")
                
                mlflow.log_metric("success", 1)
                
                return result
                
            except Exception as e:
                mlflow.log_metric("success", 0)
                mlflow.log_param("error", str(e)[:200])
                raise
    
    return wrapper


def log_extraction(func):
    """
    Decorator to log structured extraction to MLFlow.
    
    Tracks:
    - Schema hint
    - Extraction parameters
    - Response time
    - Extraction field count
    - Success/failure
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        if not MLFLOW_ENABLE_TRACKING:
            return func(*args, **kwargs)
        
        start_time = time.time()
        
        with mlflow.start_run(run_name="extraction"):
            try:
                # Log input parameters
                if "schema_hint" in kwargs:
                    import json
                    schema_str = json.dumps(kwargs["schema_hint"]) if isinstance(kwargs["schema_hint"], dict) else str(kwargs["schema_hint"])
                    mlflow.log_text(schema_str, "schema_hint.json")
                
                if "query" in kwargs:
                    mlflow.log_param("query", str(kwargs["query"])[:100])
                
                if "k" in kwargs:
                    mlflow.log_param("k", kwargs["k"])
                
                mlflow.log_param("model", DEFAULT_LM)
                
                # Execute function
                result = func(*args, **kwargs)
                
                # Log output metrics
                duration = time.time() - start_time
                mlflow.log_metric("response_time_seconds", duration)
                
                if isinstance(result, dict):
                    if "extraction" in result:
                        import json
                        mlflow.log_text(json.dumps(result["extraction"], indent=2), "extraction.json")
                        mlflow.log_metric("extracted_fields", len(result["extraction"]))
                    if "citations" in result:
                        mlflow.log_metric("citations_count", len(result["citations"]))
                
                mlflow.log_metric("success", 1)
                
                return result
                
            except Exception as e:
                mlflow.log_metric("success", 0)
                mlflow.log_param("error", str(e)[:200])
                raise
    
    return wrapper


def log_ingestion(func):
    """
    Decorator to log PDF ingestion to MLFlow.
    
    Tracks:
    - Number of PDFs processed
    - Number of items indexed
    - Processing time
    - Success/failure
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        if not MLFLOW_ENABLE_TRACKING:
            return func(*args, **kwargs)
        
        start_time = time.time()
        
        with mlflow.start_run(run_name="ingestion"):
            try:
                # Log input parameters
                if "paths" in kwargs:
                    mlflow.log_param("num_pdfs", len(kwargs["paths"]))
                    mlflow.log_text("\n".join(kwargs["paths"]), "pdf_paths.txt")
                
                # Execute function
                result = func(*args, **kwargs)
                
                # Log output metrics
                duration = time.time() - start_time
                mlflow.log_metric("processing_time_seconds", duration)
                
                if isinstance(result, dict):
                    if "indexed_items" in result:
                        mlflow.log_metric("indexed_items", result["indexed_items"])
                    if "docs" in result:
                        mlflow.log_metric("docs_processed", result["docs"])
                
                mlflow.log_metric("success", 1)
                
                return result
                
            except Exception as e:
                mlflow.log_metric("success", 0)
                mlflow.log_param("error", str(e)[:200])
                raise
    
    return wrapper


def log_retrieval_metrics(query: str, k: int, results_count: int, duration: float):
    """
    Log retrieval metrics to MLFlow.
    
    Args:
        query: Search query
        k: Requested number of results
        results_count: Actual number of results returned
        duration: Search duration in seconds
    """
    if not MLFLOW_ENABLE_TRACKING:
        return
    
    try:
        with mlflow.start_run(run_name="retrieval"):
            mlflow.log_param("query", query[:100])
            mlflow.log_param("k", k)
            mlflow.log_metric("results_count", results_count)
            mlflow.log_metric("search_time_seconds", duration)
            mlflow.log_metric("recall_rate", results_count / k if k > 0 else 0)
    except Exception as e:
        print(f"MLFlow logging failed: {e}")


def log_judge_decision(context: str, answer: str, is_correct: bool, reasoning: str = ""):
    """
    Log judge verification decision to MLFlow.
    
    Args:
        context: Context used for verification
        answer: Answer being verified
        is_correct: Judge's decision
        reasoning: Judge's reasoning (if available)
    """
    if not MLFLOW_ENABLE_TRACKING:
        return
    
    try:
        with mlflow.start_run(run_name="judge_verification"):
            mlflow.log_param("context_length", len(context))
            mlflow.log_param("answer_length", len(answer))
            mlflow.log_metric("is_correct", 1 if is_correct else 0)
            if reasoning:
                mlflow.log_text(reasoning, "judge_reasoning.txt")
    except Exception as e:
        print(f"MLFlow logging failed: {e}")


def log_model_params(params: Dict[str, Any]):
    """
    Log model configuration parameters to MLFlow.
    
    Args:
        params: Dictionary of configuration parameters
    """
    if not MLFLOW_ENABLE_TRACKING:
        return
    
    try:
        with mlflow.start_run(run_name="model_config"):
            for key, value in params.items():
                if isinstance(value, (int, float, str, bool)):
                    mlflow.log_param(key, value)
    except Exception as e:
        print(f"MLFlow logging failed: {e}")


def start_experiment(experiment_name: str):
    """
    Start a new MLFlow experiment.
    
    Args:
        experiment_name: Name of the experiment
    """
    if not MLFLOW_ENABLE_TRACKING:
        return
    
    try:
        mlflow.set_experiment(experiment_name)
        print(f"✓ Started MLFlow experiment: {experiment_name}")
    except Exception as e:
        print(f"MLFlow experiment creation failed: {e}")


def log_dspy_optimization(
    optimizer_name: str,
    trainset_size: int,
    valset_size: int,
    metric_name: str,
    initial_score: float,
    final_score: float,
    num_trials: int,
    best_params: Dict[str, Any]
):
    """
    Log DSPy optimization results to MLFlow.
    
    Args:
        optimizer_name: Name of the optimizer (BootstrapFewShot, MIPROv2, etc.)
        trainset_size: Size of training set
        valset_size: Size of validation set
        metric_name: Name of the optimization metric
        initial_score: Initial metric score
        final_score: Final metric score after optimization
        num_trials: Number of optimization trials
        best_params: Best parameters found
    """
    if not MLFLOW_ENABLE_TRACKING:
        return
    
    try:
        with mlflow.start_run(run_name=f"dspy_optimization_{optimizer_name}"):
            # Log parameters
            mlflow.log_param("optimizer", optimizer_name)
            mlflow.log_param("trainset_size", trainset_size)
            mlflow.log_param("valset_size", valset_size)
            mlflow.log_param("metric_name", metric_name)
            mlflow.log_param("num_trials", num_trials)
            
            # Log metrics
            mlflow.log_metric("initial_score", initial_score)
            mlflow.log_metric("final_score", final_score)
            mlflow.log_metric("improvement", final_score - initial_score)
            mlflow.log_metric("improvement_percent", 
                            ((final_score - initial_score) / initial_score * 100) if initial_score > 0 else 0)
            
            # Log best parameters
            import json
            mlflow.log_text(json.dumps(best_params, indent=2), "best_params.json")
            
            print(f"✓ Logged DSPy optimization: {optimizer_name}")
    except Exception as e:
        print(f"MLFlow optimization logging failed: {e}")


# Context manager for custom tracking
class MLFlowTracker:
    """
    Context manager for custom MLFlow tracking.
    
    Usage:
        with MLFlowTracker("custom_operation") as tracker:
            # Your code here
            tracker.log_param("param1", value1)
            tracker.log_metric("metric1", value1)
    """
    
    def __init__(self, run_name: str):
        self.run_name = run_name
        self.run = None
    
    def __enter__(self):
        if MLFLOW_ENABLE_TRACKING:
            self.run = mlflow.start_run(run_name=self.run_name)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.run:
            if exc_type is not None:
                mlflow.log_metric("success", 0)
                mlflow.log_param("error", str(exc_val)[:200])
            else:
                mlflow.log_metric("success", 1)
            mlflow.end_run()
    
    def log_param(self, key: str, value: Any):
        """Log a parameter."""
        if MLFLOW_ENABLE_TRACKING:
            mlflow.log_param(key, value)
    
    def log_metric(self, key: str, value: float):
        """Log a metric."""
        if MLFLOW_ENABLE_TRACKING:
            mlflow.log_metric(key, value)
    
    def log_text(self, text: str, filename: str):
        """Log text content."""
        if MLFLOW_ENABLE_TRACKING:
            mlflow.log_text(text, filename)
