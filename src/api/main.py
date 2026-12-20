# src/api/main.py
"""REST API for the MSME RAG Agent.

Start it from the project folder:

    uvicorn src.api.main:app --reload

Then open http://127.0.0.1:8000/docs to try every endpoint in the browser.
"""
import json
import os
import threading
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.financial_intelligence.alert_system import ProactiveAlertSystem
from src.financial_intelligence.health_scorer import FinancialHealthScorer

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"

app = FastAPI(
    title="MSME RAG Agent API",
    description=(
        "Answers tax, loan and government-scheme questions for small Indian businesses, "
        "and scores their financial health from GST returns."
    ),
    version="1.0.0",
)


# ── Request and response models ────────────────────────────────────
class AskRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(
        min_length=3,
        max_length=1000,
        examples=["How can I apply for a MUDRA loan and what documents do I need?"],
    )
    business_id: str = Field(default="BIZ001", examples=["BIZ001"])


class AskResponse(BaseModel):
    business_id: str
    query: str
    answer: str
    category: str
    sources: list[str]
    chunks_used: int
    grounded: bool
    timestamp: str


# ── Data ───────────────────────────────────────────────────────────
def load_business_profiles() -> list[dict]:
    path = DATA_DIR / "business_profiles.json"
    if not path.exists():
        raise HTTPException(
            status_code=503,
            detail="Business profiles not found. Run: python src/data_pipeline/generate_synthetic_data.py",
        )
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def get_business_profile(business_id: str) -> dict:
    for profile in load_business_profiles():
        if profile["business_id"] == business_id:
            return profile
    raise HTTPException(
        status_code=404,
        detail=f"Unknown business_id '{business_id}'. GET /businesses lists the valid IDs.",
    )


def load_gst_records(business_id: str) -> list[dict]:
    path = DATA_DIR / "gst_returns.csv"
    if not path.exists():
        raise HTTPException(
            status_code=503,
            detail="Sample GST data not found. Run: python src/data_pipeline/generate_synthetic_data.py",
        )
    df = pd.read_csv(path)
    records = df[df["business_id"] == business_id].to_dict("records")
    if not records:
        raise HTTPException(status_code=404, detail=f"No GST returns found for '{business_id}'.")
    return records


# ── Agents ─────────────────────────────────────────────────────────
# Loading the embedding model and building the BM25 index takes a while, so it
# happens once, on the first question, and every business's agent shares them.
_shared_components = {}
_agents = {}
_agents_lock = threading.Lock()


def _build_agent(business_id: str):
    if not os.getenv("GEMINI_API_KEY"):
        raise HTTPException(
            status_code=503,
            detail="GEMINI_API_KEY is not set. Add it to a .env file in the project folder.",
        )
    # The agent reads its data from paths relative to the project folder.
    if not Path("data/processed/knowledge_base_chunks.json").exists():
        raise HTTPException(
            status_code=503,
            detail=f"Start the API from the project folder ({PROJECT_ROOT}).",
        )

    # Imported here so the other endpoints work without a key or a vector database.
    from src.rag_engine.hybrid_search import HybridSearchEngine
    from src.rag_engine.query_classifier import QueryClassifier
    from src.rag_engine.rag_agent import MSMERAGAgent
    from src.rag_engine.vector_store import MSMEVectorStore

    if not _shared_components:
        vector_store = MSMEVectorStore()
        if sum(collection.count() for collection in vector_store.collections.values()) == 0:
            raise HTTPException(
                status_code=503,
                detail="The vector database is empty. Run: python src/rag_engine/vector_store.py",
            )
        _shared_components.update(
            vector_store=vector_store,
            search_engine=HybridSearchEngine(vector_store),
            classifier=QueryClassifier(),
        )

    return MSMERAGAgent(business_id=business_id, **_shared_components)


def get_agent(business_id: str):
    with _agents_lock:
        if business_id not in _agents:
            _agents[business_id] = _build_agent(business_id)
        return _agents[business_id]


# ── Endpoints ──────────────────────────────────────────────────────
@app.get("/health", tags=["System"])
def health():
    """Shows that the API is running."""
    return {"status": "ok"}


@app.get("/businesses", tags=["Businesses"])
def list_businesses():
    """Lists the sample businesses you can ask about."""
    return load_business_profiles()


@app.get("/businesses/{business_id}/health-score", tags=["Businesses"])
def health_score(business_id: str):
    """Scores a business's financial health out of 100 from its GST returns. Needs no API key."""
    get_business_profile(business_id)
    records = load_gst_records(business_id)
    return FinancialHealthScorer().calculate_overall_score(business_id, records)


@app.get("/businesses/{business_id}/alerts", tags=["Businesses"])
def alerts(business_id: str):
    """Lists warnings and good news worked out from GST returns, most urgent first. Needs no API key."""
    profile = get_business_profile(business_id)
    records = load_gst_records(business_id)
    return ProactiveAlertSystem().generate_all_alerts(business_id, records, profile)


@app.post("/ask", response_model=AskResponse, tags=["Agent"])
def ask(request: AskRequest):
    """Answers a question for one business and lists the documents the answer used.

    Each answer takes 10-20 seconds, because the agent waits between Gemini calls to
    stay inside the free-tier rate limit. The first question also loads the embedding model.
    """
    get_business_profile(request.business_id)
    agent = get_agent(request.business_id)
    result = agent.answer(request.question)
    if result.get("error"):
        raise HTTPException(status_code=502, detail=result["answer"])
    return {"business_id": request.business_id, **result}
