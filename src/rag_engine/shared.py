# src/rag_engine/shared.py
"""One copy of the search, shared by the REST API's agents and the MCP tools.

Loading the embedding model and building the keyword index takes a while and a few hundred MB of
memory, so it happens once, on the first question.
"""
import threading
from pathlib import Path

_parts = {}
_lock = threading.Lock()


class SearchNotReady(Exception):
    """The search can't run yet. The message says what to do about it."""


def get_search() -> dict:
    """The vector store, search engine and classifier, under the names that MSMERAGAgent takes."""
    with _lock:
        if not _parts:
            # The search reads its data from paths relative to the project folder.
            if not Path("data/processed/knowledge_base_chunks.json").exists():
                raise SearchNotReady("Start the API from the project folder, the one with README.md in it.")

            # Imported here so that everything else works without a vector database.
            from src.rag_engine.hybrid_search import HybridSearchEngine
            from src.rag_engine.query_classifier import QueryClassifier
            from src.rag_engine.vector_store import MSMEVectorStore

            vector_store = MSMEVectorStore()
            if vector_store.passages.count() == 0:
                raise SearchNotReady("The vector database is empty. Run: python src/rag_engine/vector_store.py")
            _parts.update(
                vector_store=vector_store,
                search_engine=HybridSearchEngine(vector_store),
                classifier=QueryClassifier(),
            )
        return _parts
