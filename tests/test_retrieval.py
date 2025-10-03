"""Tests for retrieval functionality."""
import pytest
import numpy as np
from embed import embed_texts, dim
from vector_store import VectorStore
from retrieval import Corpus


def test_embed_texts():
    """Test text embedding."""
    texts = ["Hello world", "Test document"]
    embs = embed_texts(texts)
    
    assert embs.shape == (2, dim())
    assert embs.dtype == np.float32
    # Check normalization (L2 norm should be ~1)
    norms = np.linalg.norm(embs, axis=1)
    assert np.allclose(norms, 1.0, atol=0.01)


def test_vector_store():
    """Test vector store operations."""
    vs = VectorStore(dim())
    
    # Add vectors
    texts = ["First document", "Second document", "Third document"]
    vecs = embed_texts(texts)
    ids = ["doc1", "doc2", "doc3"]
    payloads = [
        {"id": "doc1", "text": texts[0], "type": "text"},
        {"id": "doc2", "text": texts[1], "type": "text"},
        {"id": "doc3", "text": texts[2], "type": "text"}
    ]
    
    vs.add(ids, vecs, payloads)
    assert vs.size() == 3
    
    # Search
    query = embed_texts(["First"])
    results = vs.search(query, k=2)
    
    assert len(results) == 2
    assert results[0]["id"] == "doc1"  # Should match "First document"


def test_corpus_build_and_search():
    """Test corpus building and search."""
    corpus = Corpus()
    
    # Mock parsed documents
    parsed_docs = [
        {
            "text_items": [
                {"type": "text", "text": "Machine learning is a subset of AI", "page": 1, "source": "test.pdf", "bbox": [0, 0, 100, 100]},
                {"type": "text", "text": "Deep learning uses neural networks", "page": 2, "source": "test.pdf", "bbox": [0, 0, 100, 100]}
            ],
            "tables": [
                {"page": 3, "source": "test.pdf", "csv": "Model,Accuracy\nGPT-4,95%\nBERT,92%", "rows": [["Model", "Accuracy"], ["GPT-4", "95%"], ["BERT", "92%"]]}
            ]
        }
    ]
    
    corpus.build_from_parsed(parsed_docs)
    assert corpus.size() == 3  # 2 text items + 1 table
    
    # Search
    text_snips, table_csvs, ids = corpus.search("neural networks", k=2)
    
    assert len(ids) == 2
    assert any("neural networks" in snip.lower() for snip in text_snips)


def test_corpus_empty_search():
    """Test search on empty corpus."""
    corpus = Corpus()
    text_snips, table_csvs, ids = corpus.search("test query", k=5)
    
    assert len(text_snips) == 0
    assert len(table_csvs) == 0
    assert len(ids) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])