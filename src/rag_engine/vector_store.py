# src/rag_engine/vector_store.py
import hashlib
import json
import os
import sqlite3
import sys
import threading
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# ChromaDB refuses to start on SQLite older than 3.35, and Streamlit Community Cloud has 3.34.
# requirements.txt installs a newer copy on Linux. Use it, but only where it's needed.
if sqlite3.sqlite_version_info < (3, 35, 0):
    import pysqlite3
    sys.modules["sqlite3"] = pysqlite3

import chromadb
import numpy as np

from src.rag_engine.documents import searchable_text

# ── Embedding Model ────────────────────────────────────────────────
MODEL_NAME = "multilingual-e5-small"
MODEL_REPO = "Xenova/multilingual-e5-small"  # intfloat/multilingual-e5-small, converted to ONNX
MODEL_VERSION = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"  # Fixed, so an update can't change the results
MOST_TOKENS = 512  # The model can't read more at once. That's about 2,000 characters of English.


class EmbeddingModel:
    """
    Turns text into 384 numbers, so that texts with a similar meaning get similar numbers, even if
    one is in Hindi and the other in English.

    This is multilingual-e5-small in a 118 MB version that needs no PyTorch, so it fits on a small
    free server. It is downloaded from Hugging Face the first time a vector has to be worked out.

    Vectors for the documents are saved in data/processed/embeddings.npz. Loading them takes a
    moment, where working them out takes several seconds.
    """
    def __init__(self, saved_file: str = "data/processed/embeddings.npz",
                 model_folder: str = f"data/models/{MODEL_NAME}"):
        self.saved_file = saved_file
        self.model_folder = model_folder
        self._model = None  # Set by _load_model
        self._tokenizer = None
        self._loading = threading.Lock()  # Two visitors at once shouldn't load it twice
        self._used = {}
        self._saved = {}
        if os.path.exists(saved_file):
            with np.load(saved_file) as saved:
                self._saved = dict(zip(saved["keys"].tolist(), saved["vectors"]))
        self._in_file = set(self._saved)

    def _load_model(self):
        with self._loading:
            if self._model is not None:
                return
            import onnxruntime
            import sentencepiece
            from huggingface_hub import hf_hub_download

            print(f"Loading embedding model: {MODEL_NAME}")
            model, tokenizer = (
                hf_hub_download(MODEL_REPO, name, revision=MODEL_VERSION, local_dir=self.model_folder)
                for name in ("onnx/model_quantized.onnx", "sentencepiece.bpe.model")
            )
            self._tokenizer = sentencepiece.SentencePieceProcessor(model_file=tokenizer)
            self._model = onnxruntime.InferenceSession(model, providers=["CPUExecutionProvider"])
            print("✅ Embedding model loaded")

    def _tokens(self, text: str) -> list:
        """
        The numbers the model knows each part of a word by. They are one higher than in the tokenizer's
        own list, because the model puts its markers first: 0 starts a text, 2 ends it, 3 is unknown.
        """
        parts = [part + 1 if part else 3 for part in self._tokenizer.encode(text)]
        return [0] + parts[:MOST_TOKENS - 2] + [2]

    def _work_out(self, texts: list) -> np.ndarray:
        """One vector of length 1 per text: the average of what the model says about each token"""
        self._load_model()
        vectors = []
        for text in texts:
            tokens = np.array([self._tokens(text)], dtype=np.int64)
            inputs = {"input_ids": tokens, "attention_mask": np.ones_like(tokens),
                      "token_type_ids": np.zeros_like(tokens)}
            vector = self._model.run(None, inputs)[0][0].mean(axis=0)
            vectors.append(vector / np.linalg.norm(vector))
        return np.array(vectors, dtype=np.float32)

    @staticmethod
    def _key(text: str) -> str:
        """Saved vectors are looked up by model and text, so changing either can't leave an old one behind."""
        return hashlib.sha256(f"{MODEL_REPO} {MODEL_VERSION}\n{text}".encode("utf-8")).hexdigest()

    # The model was trained with "passage: " in front of documents and "query: " in front of questions
    def embed_passages(self, texts: list) -> list:
        """Vectors for passages from the documents, reusing saved ones"""
        keys = [self._key(text) for text in texts]
        new = {key: text for key, text in zip(keys, texts) if key not in self._saved}
        if new:
            self._saved.update(zip(new, self._work_out([f"passage: {text}" for text in new.values()])))
        self._used.update({key: self._saved[key] for key in keys})
        return [self._saved[key].tolist() for key in keys]

    def embed_question(self, text: str) -> list:
        return self._work_out([f"query: {text}"])[0].tolist()

    def save(self):
        """
        Saves every passage's vector used in this run, for next time. If the file already has exactly
        these, it is left alone: Windows packs them differently, so git would show it as changed.
        """
        if set(self._used) == self._in_file:
            return
        np.savez_compressed(self.saved_file, keys=np.array(list(self._used)),
                            vectors=np.array(list(self._used.values()), dtype=np.float32))
        self._in_file = set(self._used)


# ── Vector Store ───────────────────────────────────────────────────
class MSMEVectorStore:
    """
    The passages from the documents in ChromaDB, searched by meaning.

    A business's own figures are not in here. The agent reads those from the SQL database, so one
    business's question can never bring up another one's figures.
    """

    def __init__(self, persist_dir: str = "./data/chromadb"):
        os.makedirs(persist_dir, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.embedding_model = EmbeddingModel()
        # Vectors from two models can't be compared, so each model has a collection of its own
        self.passages = self.client.get_or_create_collection(
            name=f"passages-{MODEL_NAME}",
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,  # This class works out the vectors itself
        )
        print(f"✅ Vector store ready with {self.passages.count()} passages")

    def ingest_knowledge_base(self, chunks_file: str = "data/processed/knowledge_base_chunks.json"):
        """Stores every passage, and removes any that are no longer in the documents."""
        with open(chunks_file, "r", encoding="utf-8") as f:
            passages = json.load(f)

        ids = [passage["chunk_id"] for passage in passages]
        old = set(self.passages.get(include=[])["ids"]) - set(ids)
        if old:
            self.passages.delete(ids=list(old))
        self.passages.upsert(
            ids=ids,
            documents=[passage["text"] for passage in passages],
            metadatas=[passage["metadata"] for passage in passages],
            embeddings=self.embedding_model.embed_passages([searchable_text(p) for p in passages]),
        )
        print(f"✅ Stored {len(ids)} passages")
        return len(ids)

    def semantic_search(self, query: str, n_results: int = 5) -> list:
        """The passages closest in meaning to the question, best first."""
        if self.passages.count() == 0:
            print("Warning: The vector database is empty. Run: python src/rag_engine/vector_store.py")
            return []
        try:
            found = self.passages.query(
                query_embeddings=[self.embedding_model.embed_question(query)],
                n_results=min(n_results, self.passages.count()),
                include=["documents", "metadatas"],
            )
        except Exception as e:
            # Keyword search still runs, so carry on, but don't hide the problem
            print(f"Warning: Could not search by meaning: {type(e).__name__}: {e}")
            return []
        return [
            {"chunk_id": chunk_id, "text": text, "metadata": metadata}
            for chunk_id, text, metadata in zip(found["ids"][0], found["documents"][0], found["metadatas"][0])
        ]


# ── Main Runner ────────────────────────────────────────────────────
def build_vector_store() -> MSMEVectorStore:
    """Loads the documents into the vector database"""
    store = MSMEVectorStore()
    store.ingest_knowledge_base()
    return store


if __name__ == "__main__":
    store = build_vector_store()
    store.embedding_model.save()

    print("\n🔍 Testing search by meaning...")
    for question in ("How can I get a MUDRA loan for my business?",
                     "What relief is there if I cannot repay my loan?",
                     "GSTR-3B देर से भरने पर कितनी लेट फीस लगती है?"):
        print(f"\nQuestion: {question}")
        for passage in store.semantic_search(question, n_results=2):
            print(f"  {passage['metadata']['source_file']}: {' '.join(passage['text'].split())[:130]}...")
