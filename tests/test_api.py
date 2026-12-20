# tests/test_api.py
"""Tests for the REST API in src/api/main.py.

They need no Gemini key and no vector database: /ask uses a fake agent, and the
health score and alerts run on six sample GST returns written to a temporary folder.

Run from the project folder:  python -m pytest tests/test_api.py
"""
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import main

client = TestClient(main.app)

# (taxable value, days late) for six months. Two of the last three were filed late.
SAMPLE_MONTHS = [(400000, 0), (420000, 0), (410000, 0), (430000, 0), (440000, 15), (450000, 30)]

GOOD_RESULT = {
    "answer": "Apply at your bank with your Udyam certificate [Source 1].",
    "category": "scheme",
    "sources": ["mudra_guidelines.pdf"],
    "chunks_used": 5,
    "grounded": True,
    "timestamp": "2026-12-20T10:00:00",
}


@pytest.fixture(autouse=True)
def sample_data(tmp_path, monkeypatch):
    """Points the API at a temporary data folder holding the real profiles and sample GST returns."""
    profiles = main.PROJECT_ROOT / "data" / "processed" / "business_profiles.json"
    (tmp_path / "business_profiles.json").write_text(profiles.read_text(encoding="utf-8"), encoding="utf-8")

    rows = []
    for month, (revenue, days_late) in enumerate(SAMPLE_MONTHS, start=1):
        gst = revenue * 0.18
        rows.append({
            "business_id": "BIZ001",
            "return_period": f"{month:02d}-2025",
            "taxable_value": revenue,
            "itc_available": gst * 0.6,
            "itc_utilized": gst * 0.5,
            "net_gst_payable": gst * 0.5,
            "filed_on_time": days_late == 0,
            "late_filing_days": days_late,
        })
    pd.DataFrame(rows).to_csv(tmp_path / "gst_returns.csv", index=False)

    monkeypatch.setattr(main, "DATA_DIR", tmp_path)
    monkeypatch.setattr(main, "_agents", {})
    return tmp_path


class FakeAgent:
    """Stands in for MSMERAGAgent so the tests don't call Gemini."""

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
    assert body["sources"] == ["mudra_guidelines.pdf"]
    assert body["grounded"] is True
    assert agent.questions == ["How do I get a MUDRA loan?"]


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


def test_ask_reports_gemini_failures_as_502(monkeypatch):
    failed = {**GOOD_RESULT, "answer": "Could not generate an answer: 429 quota exceeded",
              "grounded": False, "error": True}
    use_fake_agent(monkeypatch, failed)
    response = client.post("/ask", json={"question": "How do I file GSTR-3B?"})
    assert response.status_code == 502
    assert "quota exceeded" in response.json()["detail"]


def test_ask_without_api_key_returns_503(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    response = client.post("/ask", json={"question": "How do I file GSTR-3B?"})
    assert response.status_code == 503
    assert "GEMINI_API_KEY" in response.json()["detail"]


def test_ask_outside_project_folder_returns_503(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.chdir(tmp_path)
    response = client.post("/ask", json={"question": "How do I file GSTR-3B?"})
    assert response.status_code == 503
    assert "project folder" in response.json()["detail"]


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


def test_health_score_without_gst_data(sample_data):
    (sample_data / "gst_returns.csv").unlink()
    response = client.get("/businesses/BIZ001/health-score")
    assert response.status_code == 503
    assert "generate_synthetic_data.py" in response.json()["detail"]


def test_alerts_put_repeated_late_filings_first():
    response = client.get("/businesses/BIZ001/alerts")
    assert response.status_code == 200

    alerts = response.json()
    assert alerts[0]["type"] == "CRITICAL"
    assert alerts[0]["title"] == "Repeated Late GST Filings Detected"
