"""Embedding module using Alibaba-NLP/gte-base-en-v1.5."""
from sentence_transformers import SentenceTransformer
import numpy as np
from config import EMBEDDING_MODEL

_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    """Lazy load the embedding model."""
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL, trust_remote_code=True)
    return _model


def embed_texts(texts: list[str]) -> np.ndarray:
    """
    Embed a list of texts using the configured model.
    
    Args:
        texts: List of text strings to embed
        
    Returns:
        numpy array of shape (len(texts), embedding_dim) with normalized embeddings
    """
    model = _get_model()
    embs = model.encode(
        texts,
        normalize_embeddings=True,
        batch_size=64,
        show_progress_bar=False
    )
    return np.asarray(embs, dtype="float32")


def dim() -> int:
    """
    Get the embedding dimension.
    
    Returns:
        Embedding dimension as integer
    """
    model = _get_model()
    return int(model.get_sentence_embedding_dimension())