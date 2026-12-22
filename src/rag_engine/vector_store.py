# src/rag_engine/vector_store.py
import hashlib
import json
import os
import sqlite3
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# ChromaDB refuses to start on SQLite older than 3.35, and Streamlit Community Cloud has 3.34.
# requirements.txt installs a newer copy on Linux. Use it, but only where it's needed.
if sqlite3.sqlite_version_info < (3, 35, 0):
    import pysqlite3
    sys.modules["sqlite3"] = pysqlite3

import chromadb
import numpy as np

from src.database.db import get_gst_returns, list_businesses
from src.rag_engine.documents import gst_return_passage

# ── Embedding Model ────────────────────────────────────────────────
class EmbeddingModel:
    """
    Converts any text into a 384-dimensional vector with all-MiniLM-L6-v2.

    If sentence-transformers is installed, it runs the model (and uses your GPU if you have one).
    If not, the copy of the same model that comes with ChromaDB does. Both give the same vectors,
    but ChromaDB's copy needs no PyTorch, so it fits on a small free server.

    Vectors for the documents are saved in data/processed/embeddings.npz. Loading them takes a
    moment, where working them out takes about half a minute on two CPU cores.
    """
    def __init__(self, model_name: str = "all-MiniLM-L6-v2",
                 saved_file: str = "data/processed/embeddings.npz"):
        self.model_name = model_name
        self.saved_file = saved_file
        self._encode = None  # Set by _load_model, the first time a vector has to be worked out
        self._used = {}
        self._saved = {}
        if os.path.exists(saved_file):
            with np.load(saved_file) as saved:
                self._saved = dict(zip(saved["keys"].tolist(), saved["vectors"]))

    def _load_model(self):
        print(f"Loading embedding model: {self.model_name}")
        try:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(self.model_name)
            self._encode = lambda texts: model.encode(texts, batch_size=32, normalize_embeddings=True)
        except ImportError:
            from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
            model = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])
            self._encode = lambda texts: np.array(model(texts))
        print("✅ Embedding model loaded")

    def _work_out(self, texts: list) -> np.ndarray:
        if self._encode is None:
            self._load_model()
        return self._encode(texts)

    @staticmethod
    def _key(text: str) -> str:
        """Saved vectors are looked up by their text, so editing a document can't leave an old one behind."""
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def embed(self, texts: list) -> list:
        """Convert list of texts to list of vectors, reusing saved ones"""
        keys = [self._key(text) for text in texts]
        new = [(key, text) for key, text in zip(keys, texts) if key not in self._saved]
        if new:
            for (key, _), vector in zip(new, self._work_out([text for _, text in new])):
                self._saved[key] = vector
        self._used.update({key: self._saved[key] for key in keys})
        return [self._saved[key].tolist() for key in keys]

    def embed_single(self, text: str) -> list:
        """Convert single text to vector (used for query embedding)"""
        return self._work_out([text])[0].tolist()

    def save(self):
        """Save every vector used in this run, for next time"""
        np.savez_compressed(self.saved_file, keys=np.array(list(self._used)),
                            vectors=np.array(list(self._used.values()), dtype=np.float32))


# ── Vector Store ───────────────────────────────────────────────────
class MSMEVectorStore:
    """
    ChromaDB vector store with 3 separate collections:
    1. regulatory_docs  — RBI/SEBI/Government regulations
    2. tax_docs         — GST/Income Tax documents
    3. financial_data   — Business-specific financial data
    
    Separating collections means queries go to the RIGHT place.
    A tax question won't search through loan regulations.
    """

    def __init__(self, persist_dir: str = "./data/chromadb"):
        os.makedirs(persist_dir, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=persist_dir
        )

        self.embedding_model = EmbeddingModel()

        # Create or load collections
        self.collections = {
            "regulatory": self.client.get_or_create_collection(
                name="regulatory_docs",
                metadata={"description": "RBI, SEBI, Government regulations for MSMEs"},
                configuration={"hnsw": {"space": "cosine"}}
            ),
            "tax": self.client.get_or_create_collection(
                name="tax_docs",
                metadata={"description": "GST and Income Tax documents"},
                configuration={"hnsw": {"space": "cosine"}}
            ),
            "scheme": self.client.get_or_create_collection(
                name="scheme_docs",
                metadata={"description": "Government schemes like MUDRA, Udyam"},
                configuration={"hnsw": {"space": "cosine"}}
            ),
            "research": self.client.get_or_create_collection(
                name="research_docs",
                metadata={"description": "SIDBI reports and industry benchmarks"},
                configuration={"hnsw": {"space": "cosine"}}
            ),
            "financial": self.client.get_or_create_collection(
                name="financial_data",
                metadata={"description": "Business-specific GST and bank data"},
                configuration={"hnsw": {"space": "cosine"}}
            )
        }

        print("✅ Vector store initialized with 5 collections")

    def _get_collection(self, category: str):
        """Route to correct collection based on document category"""
        routing = {
            "regulatory": "regulatory",
            "tax": "tax",
            "scheme": "scheme",
            "research": "research",
            "compliance": "scheme",
            "financial": "financial",
            "general": "regulatory"
        }
        return self.collections.get(routing.get(category, "regulatory"))

    def ingest_knowledge_base(self, chunks_file: str = "data/processed/knowledge_base_chunks.json"):
        """
        Ingests all 441 document chunks into ChromaDB.
        Embeds each chunk and stores with metadata. Chunks already there are updated.
        """
        print("\n" + "="*50)
        print("Ingesting Knowledge Base into Vector Store")
        print("="*50)

        with open(chunks_file, "r", encoding="utf-8") as f:
            chunks = json.load(f)

        print(f"Total chunks to ingest: {len(chunks)}")

        # Group chunks by category for efficient batch processing
        category_groups = {}
        for chunk in chunks:
            category = chunk["metadata"]["category"]
            if category not in category_groups:
                category_groups[category] = []
            category_groups[category].append(chunk)

        total_ingested = 0

        for category, category_chunks in category_groups.items():
            print(f"\n📥 Ingesting {len(category_chunks)} chunks — category: {category}")

            collection = self._get_collection(category)

            # Process in batches of 50 (safe for 8GB RAM)
            batch_size = 50
            for i in range(0, len(category_chunks), batch_size):
                batch = category_chunks[i:i + batch_size]

                texts = [c["text"] for c in batch]
                ids = [c["chunk_id"] for c in batch]

                # Build metadata for each chunk
                metadatas = []
                for c in batch:
                    metadatas.append({
                        "source_file": c["metadata"]["source_file"],
                        "category": c["metadata"]["category"],
                        "authority": c["metadata"]["authority"],
                        "chunk_index": str(c["chunk_index"]),
                        "topics": ", ".join(c["metadata"]["topics"][:3]),
                        "relevance_keywords": ", ".join(c["metadata"]["relevance_keywords"])
                    })

                collection.upsert(
                    documents=texts,
                    embeddings=self.embedding_model.embed(texts),
                    metadatas=metadatas,
                    ids=ids
                )

                total_ingested += len(batch)
                print(f"   ✅ Batch {i//batch_size + 1}: {len(batch)} chunks ingested")

        print(f"\n✅ Total ingested: {total_ingested} chunks")
        return total_ingested

    def ingest_financial_data(self, business_id: str, gst_data: list, bank_data: list):
        """
        Ingests business-specific financial data as searchable text.
        Each business gets its own searchable financial summary.
        """
        collection = self.collections["financial"]
        documents = []
        ids = []
        metadatas = []

        # Convert GST records to searchable text summaries
        for record in gst_data:
            passage = gst_return_passage(business_id, record)
            documents.append(passage["text"])
            ids.append(f"{business_id}_gst_{record.get('return_period', '').replace('-', '_')}")
            metadatas.append(passage["metadata"])

        if documents:
            collection.upsert(
                documents=documents,
                embeddings=self.embedding_model.embed(documents),
                metadatas=metadatas,
                ids=ids
            )
            print(f"✅ Ingested {len(documents)} GST records for {business_id}")

    def semantic_search(self, query: str, category: str = None,
                        n_results: int = 5, business_id: str = None) -> list:
        """
        Searches for relevant chunks using semantic similarity.
        If category specified, searches only that collection.
        Otherwise searches all collections.
        """
        query_embedding = self.embedding_model.embed_single(query)
        results = []

        collections_to_search = (
            [self._get_collection(category)] if category
            else list(self.collections.values())
        )

        for collection in collections_to_search:
            if collection.count() == 0:
                continue

            # Financial records are private: only ever search the asking business's own.
            where = None
            if collection.name == "financial_data":
                if business_id is None:
                    continue
                where = {"business_id": business_id}

            try:
                result = collection.query(
                    query_embeddings=[query_embedding],
                    n_results=min(n_results, collection.count()),
                    where=where,
                    include=["documents", "metadatas", "distances"]
                )

                for i, doc in enumerate(result["documents"][0]):
                    results.append({
                        "text": doc,
                        "metadata": result["metadatas"][0][i],
                        "score": 1 - result["distances"][0][i],  # Convert distance to similarity
                        "collection": collection.name
                    })
            except Exception as e:
                # Keyword search still runs, so carry on, but don't hide the problem
                print(f"Warning: Could not search {collection.name}: {e}")

        # Sort by similarity score (highest first)
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:n_results]

    def get_stats(self):
        """Shows how many chunks are in each collection"""
        print("\n📊 Vector Store Statistics:")
        print("-"*35)
        total = 0
        for name, collection in self.collections.items():
            count = collection.count()
            total += count
            print(f"   {name:15} : {count:4} chunks")
        print(f"   {'TOTAL':15} : {total:4} chunks")
        print("-"*35)


# ── Main Runner ────────────────────────────────────────────────────
def build_vector_store() -> MSMEVectorStore:
    """Loads the documents and every business's GST returns into the vector database"""
    store = MSMEVectorStore()
    store.ingest_knowledge_base()

    print("\n📥 Ingesting business financial data...")
    for business in list_businesses():
        business_id = business["business_id"]
        store.ingest_financial_data(business_id, get_gst_returns(business_id), [])

    return store


if __name__ == "__main__":
    store = build_vector_store()
    store.embedding_model.save()

    # Show stats
    store.get_stats()

    # Test semantic search
    print("\n🔍 Testing Semantic Search...")
    print("="*50)

    test_queries = [
        ("What is the GST rate and how do I file returns?", "tax"),
        ("How can I get a MUDRA loan for my business?", "scheme"),
        ("What relief options do I have if I cannot repay my loan?", "regulatory"),
    ]

    for query, category in test_queries:
        print(f"\nQuery: '{query}'")
        results = store.semantic_search(query, category=category, n_results=2)
        for i, r in enumerate(results):
            print(f"  Result {i+1} (score: {r['score']:.3f}):")
            print(f"  Source: {r['metadata'].get('source_file', 'N/A')}")
            print(f"  Text: {r['text'][:150]}...")
        print()
