"""Multi-agent ReAct orchestration using DSPy."""
import dspy
from typing import Callable, List
from adapters import json_adapter
from modules import Answerer, Extractor, Judge
from config import REACT_MAX_ITERS
import json


class OrchestrateSig(dspy.Signature):
    """Orchestrate RAG and extraction tasks."""
    request: str = dspy.InputField(desc="User's request or question")
    schema_hint: str = dspy.InputField(desc="JSON schema hint for extraction (empty string if not extracting)")
    final_answer: str = dspy.OutputField(desc="Final answer to the request")
    extraction: dict = dspy.OutputField(desc="Extracted structured data (empty dict if not extracting)")
    citations: list[str] = dspy.OutputField(desc="Source citations")


def make_agent(retrieve_fn: Callable, read_fn: Callable = None):
    """
    Create a ReAct agent with search, answer, and extract tools.
    
    Args:
        retrieve_fn: Function that takes (query, k) and returns (text_snips, table_csvs, ids)
        read_fn: Optional function to read specific document by ID (reserved for future use)
        
    Returns:
        DSPy ReAct agent
    """
    
    @dspy.tool
    def search(query: str, k: int = 6) -> dict:
        """
        Search the document corpus for relevant content.
        
        Args:
            query: Search query
            k: Number of results to retrieve
            
        Returns:
            Dictionary with snips, tables, and ids
        """
        snips, tables, ids = retrieve_fn(query, k)
        return {
            "snips": snips,
            "tables": tables,
            "ids": ids,
            "count": len(snips) + len(tables)
        }
    
    @dspy.tool
    def answer(question: str, snips: list[str], tables: list[str], ids: list[str]) -> dict:
        """
        Generate an answer based on retrieved context.
        
        Args:
            question: Question to answer
            snips: Text snippets from retrieval
            tables: Table data in CSV format
            ids: Source IDs for citations
            
        Returns:
            Dictionary with answer, citations, and ok flag
        """
        # Build context
        ctx_parts = []
        if snips:
            ctx_parts.append("# TEXT CONTENT")
            ctx_parts.extend(snips)
        if tables:
            ctx_parts.append("\n# TABLES (CSV FORMAT)")
            ctx_parts.extend(tables)
        ctx = "\n\n".join(ctx_parts)
        
        # Generate answer
        pred = Answerer(context=ctx, question=question)
        
        # Judge verification
        judge_result = Judge(context=ctx, answer=pred.answer)
        ok = bool(judge_result.factually_correct)
        
        return {
            "answer": pred.answer,
            "citations": ids,
            "ok": ok,
            "judge_reasoning": getattr(judge_result, 'reasoning', '')
        }
    
    @dspy.tool
    def extract(schema_hint: str, snips: list[str], tables: list[str]) -> dict:
        """
        Extract structured data according to schema.
        
        Args:
            schema_hint: JSON schema or structure description
            snips: Text snippets from retrieval
            tables: Table data in CSV format
            
        Returns:
            Extracted structured data as dictionary
        """
        # Build context
        ctx_parts = []
        if snips:
            ctx_parts.append("# TEXT CONTENT")
            ctx_parts.extend(snips)
        if tables:
            ctx_parts.append("\n# TABLES (CSV FORMAT)")
            ctx_parts.extend(tables)
        ctx = "\n\n".join(ctx_parts)
        
        # Extract with adapter
        pred = Extractor(adapter=json_adapter, context=ctx, schema_hint=schema_hint)
        
        return pred.extraction if hasattr(pred, 'extraction') else {}
    
    # Create tools list
    tools = [search, answer, extract]
    
    # Create and return ReAct agent
    agent = dspy.ReAct(OrchestrateSig, tools=tools, max_iters=REACT_MAX_ITERS)
    
    return agent


class AgentWrapper:
    """
    Wrapper for the ReAct agent to provide a cleaner interface.
    """
    
    def __init__(self, retrieve_fn: Callable):
        """
        Initialize the agent wrapper.
        
        Args:
            retrieve_fn: Function that takes (query, k) and returns (text_snips, table_csvs, ids)
        """
        self.agent = make_agent(retrieve_fn)
    
    def ask(self, question: str, k: int = 6) -> dict:
        """
        Ask a question and get an answer with citations.
        
        Args:
            question: User's question
            k: Number of retrieval results
            
        Returns:
            Dictionary with answer and citations
        """
        pred = self.agent(request=question, schema_hint="{}")
        return {
            "answer": pred.final_answer,
            "citations": pred.citations if hasattr(pred, 'citations') else []
        }
    
    def extract(self, schema_hint: dict | str, query: str = "extract structured data", k: int = 6) -> dict:
        """
        Extract structured data according to schema.
        
        Args:
            schema_hint: JSON schema or structure hint
            query: Query to guide retrieval
            k: Number of retrieval results
            
        Returns:
            Dictionary with extraction and citations
        """
        # Convert schema to string if needed
        if isinstance(schema_hint, dict):
            schema_str = json.dumps(schema_hint, indent=2)
        else:
            schema_str = str(schema_hint)
        
        pred = self.agent(request=query, schema_hint=schema_str)
        
        return {
            "extraction": pred.extraction if hasattr(pred, 'extraction') else {},
            "citations": pred.citations if hasattr(pred, 'citations') else []
        }