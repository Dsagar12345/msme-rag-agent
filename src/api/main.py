# src/api/main.py
"""REST API for the MSME RAG Agent, and its MCP server at /mcp.

Start it from the project folder:

    uvicorn src.api.main:app --reload

Then open http://127.0.0.1:8000/docs to try every endpoint in the browser.
"""
import os
import threading
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from src.database import db
from src.financial_intelligence.alert_system import ProactiveAlertSystem
from src.financial_intelligence.health_scorer import FinancialHealthScorer
from src.mcp_server.server import build_mcp_server
from src.rag_engine.documents import describe_source
from src.rag_engine.shared import SearchNotReady, get_search

load_dotenv()

DB_PATH = db.DB_PATH

# The addresses the API answers at. Without this list, a website you open could point its own name at
# this computer, and its page could then send questions to /ask and use up your Gemini limit.
ALLOWED_HOSTS = ["127.0.0.1", "localhost"]

# What to tell the caller when there is no answer. The details are in the server's logs.
MODEL_PROBLEMS = {
    "no key": (503, "There is no AI model. Put GEMINI_API_KEY or LOCAL_MODEL in a .env file in the project folder."),
    "bad key": (503, "Google doesn't accept the GEMINI_API_KEY in the .env file."),
    "limit": (503, "The limit on Gemini answers is used up for now. Try again later."),
    "busy": (503, "Too many questions are waiting for Gemini. Try again in a minute."),
    "error": (502, "The AI model didn't answer. Try again in a minute."),
    "unbacked": (502, "The AI's answer had something in it that it didn't find anywhere, so it isn't shown. Ask again in "
                      "other words."),
}

mcp_server = build_mcp_server()
# Each request stands alone, so a restart of the API doesn't break a chat that is open in a browser.
mcp_app = mcp_server.streamable_http_app(stateless_http=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with mcp_server.session_manager.run():
        yield


app = FastAPI(
    title="MSME RAG Agent API",
    description=(
        "Answers tax, loan and government-scheme questions for small Indian businesses, and questions "
        "about their own figures. Scores their financial health from GST returns."
    ),
    version="2.0.0",
    lifespan=lifespan,
)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)


@app.exception_handler(db.DatabaseNotBuilt)
@app.exception_handler(SearchNotReady)
def not_ready(request: Request, error: Exception):
    return JSONResponse(status_code=503, content={"detail": str(error)})


# ── Request and response models ────────────────────────────────────
class AskRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(
        min_length=3,
        max_length=1000,
        examples=["Were my sales this year above the limit for GST registration?"],
    )
    business_id: str = Field(default="BIZ001", examples=["BIZ001"])


class Source(BaseModel):
    number: int = Field(description="The 2 in [Source 2]")
    title: str
    publisher: str
    date: str = Field(description="When a document was published, or the months that a report covers")
    note: str = Field(description="What has changed since. Empty if nothing is known.")
    text: str


class AskResponse(BaseModel):
    business_id: str
    query: str
    answer: str
    looked_up: list[str] = Field(description="What the agent did to find the answer, in order")
    sources: list[Source] = Field(description="Everything it found. The answer cites them by number.")
    grounded: bool | None = Field(description="True if the sources back the answer. null if that wasn't checked")
    doubts: list[str] = Field(description="What the sources don't back")
    timestamp: str


# ── Data ───────────────────────────────────────────────────────────
def get_business_profile(business_id: str) -> dict:
    profile = db.get_business(business_id, DB_PATH)
    if profile is None:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown business_id '{business_id}'. GET /businesses lists the valid IDs.",
        )
    return profile


def load_gst_records(business_id: str) -> list[dict]:
    records = db.get_gst_returns(business_id, db_path=DB_PATH)
    if not records:
        raise HTTPException(status_code=404, detail=f"No GST returns found for '{business_id}'.")
    return records


# ── Agents ─────────────────────────────────────────────────────────
# One agent for each business, made on its first question. They all share one copy of the search.
_agents = {}
_agents_lock = threading.Lock()


def _build_agent(business_id: str):
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("LOCAL_MODEL")):
        raise HTTPException(*MODEL_PROBLEMS["no key"])
    # Imported here so the other endpoints work without a model or a vector database.
    from src.agent.agent import MSMERAGAgent

    return MSMERAGAgent(business_id, get_search(), DB_PATH)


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
    return db.list_businesses(DB_PATH)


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
    """Answers a question for one business, and says what the answer is based on.

    The agent decides whether to search the documents, read the business's own figures, or both. It
    calls the AI model three times or more, so an answer takes a while. The first question also loads
    the embedding model.
    """
    get_business_profile(request.business_id)
    agent = get_agent(request.business_id)
    result = agent.answer(request.question)
    if result.get("error"):
        raise HTTPException(*MODEL_PROBLEMS.get(result["problem"], MODEL_PROBLEMS["error"]))
    sources = [{"number": number, "text": source["text"], **describe_source(source["metadata"])}
               for number, source in enumerate(result["passages"], start=1)]
    return {"business_id": request.business_id, **result, "sources": sources}


# ── MCP server ─────────────────────────────────────────────────────
# It answers at /mcp. It comes last, because a mount at "/" takes every path that nothing above it does.
app.mount("/", mcp_app)
