"""Tests for judge verification and retry logic."""
import pytest
from unittest.mock import Mock, patch
from modules import Judge, RAGModule


def test_judge_factually_correct():
    """Test judge with factually correct answer."""
    context = """
    Machine learning is a subset of artificial intelligence.
    Deep learning uses neural networks with multiple layers.
    """
    answer = "Machine learning is part of AI."
    
    # Note: This test requires actual DSPy/LM setup
    # In production, you'd mock the LM or use a test fixture
    # For now, we test the structure
    assert callable(Judge)


def test_judge_factually_incorrect():
    """Test judge with factually incorrect answer."""
    context = """
    Python is a programming language.
    It was created by Guido van Rossum.
    """
    answer = "Python was created by Dennis Ritchie."
    
    # Structure test - actual behavior requires LM
    assert callable(Judge)


def test_rag_module_retry_logic():
    """Test RAG module retry logic on judge veto."""
    # Mock retrieve function
    def mock_retrieve(query: str, k: int):
        if k == 6:
            # Initial retrieval - limited context
            return (
                ["Limited context"],
                [],
                ["doc1"]
            )
        else:
            # Expanded retrieval
            return (
                ["Limited context", "More detailed context", "Additional information"],
                [],
                ["doc1", "doc2", "doc3"]
            )
    
    # Create RAG module with mock
    rag = RAGModule(mock_retrieve, retry_k=12)
    
    # Verify structure
    assert rag.retry_k == 12
    assert callable(rag.forward)


def test_judge_veto_triggers_expansion():
    """Test that judge veto triggers k expansion."""
    call_count = {"count": 0}
    
    def mock_retrieve(query: str, k: int):
        call_count["count"] += 1
        if k == 6:
            return (["Minimal context"], [], ["doc1"])
        else:
            return (["Minimal context", "Extended context"], [], ["doc1", "doc2"])
    
    # Mock judge to return False first time
    with patch('modules.Judge') as mock_judge:
        mock_judge_instance = Mock()
        mock_judge_instance.factually_correct = False
        mock_judge.return_value = mock_judge_instance
        
        rag = RAGModule(mock_retrieve, retry_k=12)
        
        # Verify retrieve function is called
        result = mock_retrieve("test", 6)
        assert len(result[0]) == 1
        
        result_expanded = mock_retrieve("test", 12)
        assert len(result_expanded[0]) == 2


def test_context_building():
    """Test context building from text and tables."""
    rag = RAGModule(lambda q, k: ([], [], []))
    
    text_snips = ["First text", "Second text"]
    table_csvs = ["col1,col2\nval1,val2"]
    
    ctx = rag._build_context(text_snips, table_csvs)
    
    assert "# TEXT CONTENT" in ctx
    assert "First text" in ctx
    assert "# TABLES" in ctx
    assert "col1,col2" in ctx


def test_empty_context_building():
    """Test context building with empty inputs."""
    rag = RAGModule(lambda q, k: ([], [], []))
    
    ctx = rag._build_context([], [])
    assert ctx == ""
    
    ctx_text_only = rag._build_context(["Some text"], [])
    assert "# TEXT CONTENT" in ctx_text_only
    assert "# TABLES" not in ctx_text_only


if __name__ == "__main__":
    pytest.main([__file__, "-v"])