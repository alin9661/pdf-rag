"""Tests for JSON extraction and schema validation."""
import pytest
from pydantic import BaseModel, ValidationError
from typing import List
import json


class ResearchPaper(BaseModel):
    """Schema for research paper metadata."""
    title: str
    authors: List[str]
    published: str
    abstract: str = ""


class GenericFacts(BaseModel):
    """Schema for generic facts extraction."""
    facts: List[str]
    source: str = ""


def test_research_paper_schema_valid():
    """Test valid research paper extraction."""
    extraction = {
        "title": "Deep Learning for NLP",
        "authors": ["John Doe", "Jane Smith"],
        "published": "2024-01-15",
        "abstract": "This paper explores deep learning techniques for natural language processing."
    }
    
    # Should not raise
    paper = ResearchPaper.model_validate(extraction)
    assert paper.title == "Deep Learning for NLP"
    assert len(paper.authors) == 2


def test_research_paper_schema_invalid():
    """Test invalid research paper extraction."""
    extraction = {
        "title": "Deep Learning for NLP",
        # Missing required 'authors' field
        "published": "2024-01-15"
    }
    
    with pytest.raises(ValidationError):
        ResearchPaper.model_validate(extraction)


def test_generic_facts_schema_valid():
    """Test valid generic facts extraction."""
    extraction = {
        "facts": [
            "Machine learning is a subset of AI",
            "Deep learning uses neural networks",
            "Transformers revolutionized NLP"
        ],
        "source": "AI Textbook Chapter 3"
    }
    
    facts = GenericFacts.model_validate(extraction)
    assert len(facts.facts) == 3
    assert facts.source == "AI Textbook Chapter 3"


def test_generic_facts_schema_minimal():
    """Test minimal valid generic facts extraction."""
    extraction = {
        "facts": ["Single fact"]
    }
    
    # Should not raise (source has default)
    facts = GenericFacts.model_validate(extraction)
    assert len(facts.facts) == 1
    assert facts.source == ""


def test_json_schema_hint_format():
    """Test that schema hints are properly formatted."""
    schema = {
        "title": "",
        "authors": [],
        "published": ""
    }
    
    schema_str = json.dumps(schema, indent=2)
    assert "title" in schema_str
    assert "authors" in schema_str
    assert "published" in schema_str


def test_extraction_with_nested_structure():
    """Test extraction with nested structure."""
    class Author(BaseModel):
        name: str
        affiliation: str = ""
    
    class Paper(BaseModel):
        title: str
        authors: List[Author]
    
    extraction = {
        "title": "Test Paper",
        "authors": [
            {"name": "Alice", "affiliation": "MIT"},
            {"name": "Bob"}
        ]
    }
    
    paper = Paper.model_validate(extraction)
    assert len(paper.authors) == 2
    assert paper.authors[0].affiliation == "MIT"
    assert paper.authors[1].affiliation == ""


if __name__ == "__main__":
    pytest.main([__file__, "-v"])