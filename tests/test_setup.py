# tests/test_setup.py
"""Checks a new installation: ChromaDB, the embedding model's download, and a real call to Gemini.

Run it by itself from the project folder: python tests/test_setup.py
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chromadb
from dotenv import load_dotenv
from google import genai

from src.rag_engine.gemini import GEMINI_MODEL
from src.rag_engine.vector_store import EmbeddingModel

load_dotenv()


def test_chromadb():
    client = chromadb.Client()
    client.create_collection("test", embedding_function=None)
    print("ChromaDB working ✅")


def test_embedding_model():
    model = EmbeddingModel()
    question = model.embed_question("मुद्रा लोन कौन ले सकता है?")
    loan, fuel = model.embed_passages(["Who can get a MUDRA loan", "GST on petrol and diesel"])

    def closeness(passage):
        return sum(a * b for a, b in zip(question, passage))

    if closeness(loan) > closeness(fuel):
        print("Embedding model working ✅ — it matched a question in Hindi with the right text in English")
    else:
        print("The embedding model gives wrong results ❌ — delete data/models and run this again")


def test_gemini():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("Gemini API key not found ❌ — check your .env file")
        return
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(model=GEMINI_MODEL, contents="Say exactly: setup working")
    print(f"Gemini API working ✅ — {response.text}")


if __name__ == "__main__":
    print("="*40)
    print("MSME RAG Agent — Setup Test")
    print("="*40)
    test_chromadb()
    test_embedding_model()
    test_gemini()
    print("="*40)
