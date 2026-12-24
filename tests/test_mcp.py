# tests/test_mcp.py
"""Tests for the MCP tools in src/mcp_server/server.py.

They need no AI model, no key and no vector database: a client calls the tools in memory, on a fake
search and a temporary database.

Run from the project folder:  python -m pytest tests/test_mcp.py
"""
import asyncio
from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient
from mcp import Client

from src.api import main
from src.data_pipeline.generate_synthetic_data import BUSINESS_PROFILES, generate_business_profile
from src.database.db import build_database
from src.mcp_server.server import build_mcp_server
from src.rag_engine.shared import SearchNotReady

# (sales, days late) for four months
MONTHS = [(400000, 0), (420000, 0), (440000, 15), (450000, 30)]


class FakeSearch:
    """Finds the same passage every time, and remembers what it was asked."""

    def __init__(self):
        self.calls = []

    def hybrid_search(self, query, n_results=5):
        self.calls.append((query, n_results))
        return [{"text": "Loans up to ₹10 lakh need no collateral.",
                 "metadata": {"source_file": "mudra_scheme_guide.pdf"}}]


@pytest.fixture
def database(tmp_path):
    returns = []
    for month, (sales, days_late) in enumerate(MONTHS, start=1):
        due_date = date(2025, month + 1, 20)
        returns.append({
            "business_id": "BIZ001", "period_start": f"2025-{month:02d}-01", "taxable_value": sales,
            "cgst_collected": sales * 0.09, "sgst_collected": sales * 0.09, "igst_collected": 0,
            "itc_available": sales * 0.1, "itc_utilized": sales * 0.08, "net_gst_payable": sales * 0.1,
            "due_date": due_date.isoformat(), "filing_date": (due_date + timedelta(days=days_late)).isoformat(),
        })
    path = tmp_path / "msme.db"
    build_database([generate_business_profile(business) for business in BUSINESS_PROFILES], returns, [], path)
    return path


@pytest.fixture
def search():
    return FakeSearch()


@pytest.fixture
def server(database, search):
    return build_mcp_server(lambda: {"search_engine": search}, database)


def call(server, tool, **arguments):
    async def run():
        async with Client(server) as client:
            return await client.call_tool(tool, arguments)
    return asyncio.run(run())


def error_from(result):
    assert result.is_error
    return result.content[0].text


# ── The tools ──────────────────────────────────────────────────────
def test_every_tool_only_reads_and_says_what_it_does(server):
    async def run():
        async with Client(server) as client:
            return (await client.list_tools()).tools

    tools = asyncio.run(run())
    assert [tool.name for tool in tools] == ["search_documents", "list_businesses", "get_gst_returns",
                                             "get_financial_health"]
    for tool in tools:
        assert tool.annotations.read_only_hint is True
        assert tool.title and tool.description


def test_search_gives_each_passage_its_documents_date_and_what_changed(server, search):
    result = call(server, "search_documents", question="collateral for a MUDRA loan", max_results=3)

    passage = result.structured_content["passages"][0]
    assert passage["title"] == "MUDRA loan scheme: salient features"
    assert passage["date"] == "undated"
    assert "₹20 lakh on 1 April 2026" in passage["changed_since"]
    assert passage["text"] == "Loans up to ₹10 lakh need no collateral."
    assert search.calls == [("collateral for a MUDRA loan", 3)]


@pytest.mark.parametrize("arguments", [{"question": "hi"}, {"question": "x" * 301},
                                       {"question": "What is GST?", "max_results": 50}])
def test_search_refuses_a_question_or_a_limit_out_of_bounds(server, search, arguments):
    assert call(server, "search_documents", **arguments).is_error
    assert search.calls == []


def test_search_says_what_to_do_when_it_is_not_ready(database):
    def not_ready():
        raise SearchNotReady("The vector database is empty. Run: python src/rag_engine/vector_store.py")

    result = call(build_mcp_server(not_ready, database), "search_documents", question="What is GST?")
    assert "vector_store.py" in error_from(result)


def test_businesses_are_listed_without_their_gstin(server):
    result = call(server, "list_businesses")
    businesses = result.structured_content["businesses"]
    assert [business["business_id"] for business in businesses] == ["BIZ001", "BIZ002", "BIZ003"]
    assert "gstin" not in businesses[0]


def test_gst_returns_are_the_latest_ones_oldest_first(server):
    result = call(server, "get_gst_returns", business_id="BIZ001", months=2)
    returns = result.structured_content["returns"]
    assert [(r["month"], r["sales"], r["days_late"]) for r in returns] == [("2025-03", 440000, 15),
                                                                          ("2025-04", 450000, 30)]
    assert returns[-1]["tax_on_sales"] == 81000
    assert returns[-1]["paid_in_cash"] == 45000


def test_financial_health_has_a_score_its_parts_and_alerts(server):
    health = call(server, "get_financial_health", business_id="BIZ001").structured_content
    assert 0 <= health["score"] <= 100
    assert [part["name"] for part in health["parts"]] == ["GST compliance", "Revenue stability", "Liquidity",
                                                          "Growth", "Tax efficiency"]
    assert all(part["reason"] for part in health["parts"])
    assert health["alerts"][0]["level"] == "CRITICAL"


@pytest.mark.parametrize("tool", ["get_gst_returns", "get_financial_health"])
def test_a_wrong_business_id_says_where_to_find_the_right_ones(server, tool):
    assert "list_businesses" in error_from(call(server, tool, business_id="BIZ999"))
    assert "no GST returns" in error_from(call(server, tool, business_id="BIZ002"))


def test_a_missing_database_says_how_to_build_it(search, tmp_path):
    server = build_mcp_server(lambda: {"search_engine": search}, tmp_path / "missing.db")
    assert "generate_synthetic_data.py" in error_from(call(server, "list_businesses"))
    assert "generate_synthetic_data.py" in error_from(call(server, "get_gst_returns", business_id="BIZ001"))


# ── Over HTTP ──────────────────────────────────────────────────────
def test_the_api_serves_the_tools_and_refuses_other_websites():
    request = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
    headers = {"Accept": "application/json, text/event-stream", "MCP-Protocol-Version": "2025-11-25"}

    with TestClient(main.app, base_url="http://127.0.0.1:8000") as client:
        answer = client.post("/mcp", json=request, headers=headers)
        assert answer.status_code == 200
        assert "search_documents" in answer.text

        # The page in web/ runs on localhost. Any other site a visitor has open mustn't reach the tools.
        own_page = client.post("/mcp", json=request, headers={**headers, "Origin": "http://localhost:5173"})
        assert own_page.status_code == 200
        other_site = client.post("/mcp", json=request, headers={**headers, "Origin": "https://example.com"})
        assert other_site.status_code == 403

        assert client.get("/health").json() == {"status": "ok"}  # The mount doesn't hide the API
