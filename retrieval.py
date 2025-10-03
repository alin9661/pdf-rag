"""Retrieval module combining text and table search."""
from typing import List, Tuple, Dict
import numpy as np
from embed import embed_texts, dim
from vector_store import VectorStore


class Corpus:
    """
    Corpus manager for indexing and retrieving text and table content.
    """
    
    def __init__(self):
        """Initialize the corpus with a vector store."""
        self.vs = VectorStore(dim())
    
    def build_from_parsed(self, parsed_docs: List[dict]) -> None:
        """
        Build the vector index from parsed PDF documents.
        
        Args:
            parsed_docs: List of dictionaries from parse_pdf() containing
                        text_items and tables
        """
        ids: List[str] = []
        texts: List[str] = []
        payloads: List[Dict] = []
        
        for pd in parsed_docs:
            # Index text items
            for it in pd["text_items"]:
                id_ = f"{it['source']}#p{it['page']}#t{len(ids)}"
                ids.append(id_)
                texts.append(it["text"])
                payloads.append({
                    "id": id_,
                    "type": it["type"],
                    "text": it["text"],
                    "meta": {
                        "source": it["source"],
                        "page": it["page"],
                        "bbox": it.get("bbox")
                    }
                })
            
            # Index tables (using CSV representation)
            for tb in pd["tables"]:
                id_ = f"{tb['source']}#p{tb['page']}#table{len(ids)}"
                ids.append(id_)
                texts.append(tb["csv"])  # Embed CSV text representation
                payloads.append({
                    "id": id_,
                    "type": "table",
                    "text": tb["csv"],
                    "meta": {
                        "source": tb["source"],
                        "page": tb["page"]
                    }
                })
        
        if ids:
            vecs = embed_texts(texts)
            self.vs.add(ids, vecs, payloads)
    
    def search(self, query: str, k: int = 6) -> Tuple[List[str], List[str], List[str]]:
        """
        Search the corpus for relevant text and tables.
        
        Args:
            query: Search query string
            k: Number of results to retrieve
            
        Returns:
            Tuple of (text_snippets, table_csvs, ids)
        """
        qv = embed_texts([query])
        hits = self.vs.search(qv, k=k)
        
        text_snips: List[str] = []
        table_csvs: List[str] = []
        ids: List[str] = []
        
        for h in hits:
            ids.append(h["id"])
            if h["type"] == "table":
                table_csvs.append(h["text"])
            else:
                text_snips.append(h["text"])
        
        return text_snips, table_csvs, ids
    
    def size(self) -> int:
        """Return the number of indexed items."""
        return self.vs.size()