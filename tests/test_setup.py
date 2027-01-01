# tests/test_setup.py
"""Checks a new installation: ChromaDB, the embedding model's download, and a real call to the AI model.

Run it by itself from the project folder: python tests/test_setup.py
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chromadb
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

from src.agent.model import GEMINI_MODEL, LOCAL_MODEL, ModelUnavailable, ask_model, get_model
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


def test_model():
    model = get_model()
    if model is None:
        print("No AI model ❌ — put GEMINI_API_KEY or LOCAL_MODEL in your .env file")
        return
    try:
        reply = ask_model(model, [HumanMessage("Say exactly: setup working")])
        print(f"{LOCAL_MODEL or GEMINI_MODEL} working ✅ — {reply.text}")
    except ModelUnavailable as problem:
        print(f"{LOCAL_MODEL or GEMINI_MODEL} doesn't answer ❌ — {problem}")


if __name__ == "__main__":
    print("="*40)
    print("MSME RAG Agent — Setup Test")
    print("="*40)
    test_chromadb()
    test_embedding_model()
    test_model()
    print("="*40)
