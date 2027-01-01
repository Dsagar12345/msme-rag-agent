# tests/test_api.py
"""Tests for the REST API in src/api/main.py.

They need no AI model and no vector database: /ask uses a fake agent or database, and the
health score and alerts run on six sample GST returns in a temporary database.

Run from the project folder:  python -m pytest tests/test_api.py
"""
from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

from src.api import main
from src.data_pipeline.generate_synthetic_data import BUSINESS_PROFILES, generate_business_profile
from src.database.db import build_database
from src.rag_engine import shared, vector_store

client = TestClient(main.app, base_url="http://127.0.0.1:8000")

# (taxable value, days late) for six months. Two of the last three were filed late.
SAMPLE_MONTHS = [(400000, 0), (420000, 0), (410000, 0), (430000, 0), (440000, 15), (450000, 30)]

GOOD_RESULT = {
    "answer": "Apply at your bank with your Udyam certificate [Source 1].",
    "looked_up": ["Searched the documents for “MUDRA loan application”"],
    "passages": [{"text": "MUDRA loans are given through banks.", "table": None,
                  "metadata": {"source_file": "mudra_scheme_guide.pdf"}}],
    "grounded": True,
    "doubts": [],
    "timestamp": "2026-12-20T10:00:00",
}


@pytest.fixture(autouse=True)
def sample_database(tmp_path, monkeypatch):
    """Points the API at a temporary database: the three real businesses, and six GST returns for one."""
    returns = []
    for month, (revenue, days_late) in enumerate(SAMPLE_MONTHS, start=1):
        tax = revenue * 0.18
        due_date = date(2025, month + 1, 20)
        returns.append({
            "business_id": "BIZ001",
            "period_start": f"2025-{month:02d}-01",
            "taxable_value": revenue,
            "cgst_collected": tax / 2,
            "sgst_collected": tax / 2,
            "igst_collected": 0,
            "itc_available": tax * 0.6,
            "itc_utilized": tax * 0.5,
            "net_gst_payable": tax * 0.5,
            "due_date": due_date.isoformat(),
            "filing_date": (due_date + timedelta(days=days_late)).isoformat(),
        })

    db_path = tmp_path / "msme.db"
    build_database([generate_business_profile(b) for b in BUSINESS_PROFILES], returns, [], db_path)
    monkeypatch.setattr(main, "DB_PATH", db_path)
    monkeypatch.setattr(main, "_agents", {})
    return db_path


class FakeAgent:
    """Stands in for MSMERAGAgent so the tests need no AI model."""

    def __init__(self, result):
        self.result = result
        self.questions = []

    def answer(self, query):
        self.questions.append(query)
        return {"query": query, **self.result}


def use_fake_agent(monkeypatch, result=GOOD_RESULT):
    agent = FakeAgent(result)
    monkeypatch.setattr(main, "get_agent", lambda business_id: agent)
    return agent


# ── System and businesses ──────────────────────────────────────────
def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_list_businesses():
    response = client.get("/businesses")
    assert response.status_code == 200
    assert [b["business_id"] for b in response.json()] == ["BIZ001", "BIZ002", "BIZ003"]


# ── /ask ───────────────────────────────────────────────────────────
def test_ask_returns_the_agents_answer(monkeypatch):
    agent = use_fake_agent(monkeypatch)
    response = client.post("/ask", json={"question": "How do I get a MUDRA loan?", "business_id": "BIZ001"})

    assert response.status_code == 200
    body = response.json()
    assert body["business_id"] == "BIZ001"
    assert body["query"] == "How do I get a MUDRA loan?"
    assert body["answer"] == GOOD_RESULT["answer"]
    assert body["looked_up"] == ["Searched the documents for “MUDRA loan application”"]
    assert [(source["number"], source["title"]) for source in body["sources"]] == [
        (1, "MUDRA loan scheme: salient features")]
    assert body["sources"][0]["note"].startswith("Its ₹10 lakh limit")
    assert body["sources"][0]["text"] == "MUDRA loans are given through banks."
    assert body["grounded"] is True
    assert agent.questions == ["How do I get a MUDRA loan?"]


@pytest.mark.parametrize("host, status_code", [("evil.example:8000", 400), ("localhost:5173", 200)])
def test_answers_only_at_this_computers_own_addresses(monkeypatch, host, status_code):
    """A website can point its own name at this computer. Only the Host header then gives it away."""
    agent = use_fake_agent(monkeypatch)
    response = client.post("/ask", json={"question": "How do I apply for a MUDRA loan?"}, headers={"Host": host})
    assert response.status_code == status_code
    assert len(agent.questions) == (1 if status_code == 200 else 0)


def test_ask_says_when_the_answer_could_not_be_checked(monkeypatch):
    use_fake_agent(monkeypatch, {**GOOD_RESULT, "grounded": None})
    response = client.post("/ask", json={"question": "How do I get a MUDRA loan?"})
    assert response.status_code == 200
    assert response.json()["grounded"] is None


def test_ask_uses_biz001_by_default(monkeypatch):
    use_fake_agent(monkeypatch)
    response = client.post("/ask", json={"question": "What is Section 44AD?"})
    assert response.status_code == 200
    assert response.json()["business_id"] == "BIZ001"


def test_ask_rejects_unknown_business(monkeypatch):
    def fail(business_id):
        raise AssertionError("no agent should be built for an unknown business")

    monkeypatch.setattr(main, "get_agent", fail)
    response = client.post("/ask", json={"question": "What is GST?", "business_id": "BIZ999"})
    assert response.status_code == 404
    assert "BIZ999" in response.json()["detail"]


@pytest.mark.parametrize("question", ["", "   ", "hi", "x" * 1001])
def test_ask_rejects_empty_short_or_long_questions(monkeypatch, question):
    use_fake_agent(monkeypatch)
    response = client.post("/ask", json={"question": question})
    assert response.status_code == 422


@pytest.mark.parametrize("problem, status_code, message", [
    ("limit", 503, "limit on Gemini answers is used up"),
    ("busy", 503, "Try again in a minute"),
    ("error", 502, "The AI model didn't answer"),
    ("unbacked", 502, "so it isn't shown"),
])
def test_ask_says_why_there_is_no_answer(monkeypatch, problem, status_code, message):
    use_fake_agent(monkeypatch, {**GOOD_RESULT, "grounded": None, "error": True, "problem": problem})
    response = client.post("/ask", json={"question": "How do I file GSTR-3B?"})
    assert response.status_code == status_code
    assert message in response.json()["detail"]


def test_ask_without_a_model_returns_503(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("LOCAL_MODEL", raising=False)
    response = client.post("/ask", json={"question": "How do I file GSTR-3B?"})
    assert response.status_code == 503
    assert "GEMINI_API_KEY" in response.json()["detail"]


def test_ask_outside_project_folder_returns_503(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.chdir(tmp_path)
    response = client.post("/ask", json={"question": "How do I file GSTR-3B?"})
    assert response.status_code == 503
    assert "project folder" in response.json()["detail"]
    assert "/" not in response.json()["detail"]  # Where the server keeps its files is nobody's business


class FakeVectorStore:
    """A vector database with a set number of passages, that finds nothing."""
    number_of_passages = 0

    def __init__(self):
        self.passages = type("Collection", (), {"count": lambda _: self.number_of_passages})()

    def semantic_search(self, query, n_results=5):
        return []


@pytest.fixture
def fake_vector_store(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(vector_store, "MSMEVectorStore", FakeVectorStore)
    monkeypatch.setattr(shared, "_engine", None)
    return FakeVectorStore


def test_ask_with_an_empty_vector_database_returns_503(fake_vector_store):
    response = client.post("/ask", json={"question": "How do I file GSTR-3B?"})
    assert response.status_code == 503
    assert "vector_store.py" in response.json()["detail"]


def test_agents_share_one_search_engine(fake_vector_store, monkeypatch):
    monkeypatch.setattr(fake_vector_store, "number_of_passages", 1)
    first, second = main.get_agent("BIZ001"), main.get_agent("BIZ002")
    assert first is not second
    assert first.search_engine is second.search_engine
    assert len(first.look_up_without_model("How do I file GSTR-3B?")) == 5


# ── Health score and alerts ────────────────────────────────────────
def test_health_score():
    response = client.get("/businesses/BIZ001/health-score")
    assert response.status_code == 200

    report = response.json()
    assert report["business_id"] == "BIZ001"
    assert set(report["scores"]) == {"gst_compliance", "revenue_stability", "liquidity",
                                     "growth", "tax_efficiency"}
    # 4 of 6 returns on time (66.7), minus 5 because they were 7.5 days late on average.
    assert report["scores"]["gst_compliance"]["score"] == 61.7
    assert 0 <= report["overall_score"] <= 100


def test_health_score_unknown_business():
    response = client.get("/businesses/BIZ999/health-score")
    assert response.status_code == 404


def test_health_score_business_without_returns():
    response = client.get("/businesses/BIZ002/health-score")
    assert response.status_code == 404
    assert "No GST returns" in response.json()["detail"]


def test_health_score_without_a_database(sample_database):
    sample_database.unlink()
    response = client.get("/businesses/BIZ001/health-score")
    assert response.status_code == 503
    assert "generate_synthetic_data.py" in response.json()["detail"]


def test_alerts_put_repeated_late_filings_first():
    response = client.get("/businesses/BIZ001/alerts")
    assert response.status_code == 200

    alerts = response.json()
    assert alerts[0]["type"] == "CRITICAL"
    assert alerts[0]["title"] == "Repeated Late GST Filings Detected"
