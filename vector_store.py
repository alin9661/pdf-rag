"""FAISS-based vector store for retrieval."""
import faiss
import numpy as np
from typing import List, Dict, Any


class VectorStore:
    """
    Simple FAISS inner-product vector store.
    Stores vectors with associated IDs and payload metadata.
    """
    
    def __init__(self, d: int):
        """
        Initialize the vector store.
        
        Args:
            d: Embedding dimension
        """
        self.index = faiss.IndexFlatIP(d)  # Inner product (cosine with normalized vectors)
        self.ids: list[str] = []
        self.payloads: dict[str, Dict[str, Any]] = {}
    
    def add(self, ids: List[str], vecs: np.ndarray, payloads: List[Dict[str, Any]]) -> None:
        """
        Add vectors to the index.
        
        Args:
            ids: List of unique identifiers
            vecs: numpy array of shape (n, d) with embeddings
            payloads: List of metadata dictionaries for each vector
        """
        assert len(ids) == vecs.shape[0] == len(payloads), \
            f"Mismatched lengths: ids={len(ids)}, vecs={vecs.shape[0]}, payloads={len(payloads)}"
        
        self.index.add(vecs.astype("float32"))
        self.ids.extend(ids)
        for i, p in zip(ids, payloads):
            self.payloads[i] = p
    
    def search(self, q: np.ndarray, k: int = 6) -> List[Dict[str, Any]]:
        """
        Search for top-k nearest neighbors.
        
        Args:
            q: Query vector of shape (1, d)
            k: Number of results to return
            
        Returns:
            List of payload dictionaries for the top-k matches
        """
        if self.index.ntotal == 0:
            return []
        
        k = min(k, self.index.ntotal)  # Don't request more than available
        D, I = self.index.search(q.astype("float32"), k)
        
        hits = []
        for idx in I[0]:
            if idx < len(self.ids):  # Safety check
                id_ = self.ids[idx]
                hits.append(self.payloads[id_])
        return hits
    
    def size(self) -> int:
        """Return the number of vectors in the index."""
        return self.index.ntotal