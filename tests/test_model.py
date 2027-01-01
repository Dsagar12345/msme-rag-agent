# tests/test_model.py
"""Tests for the calls to a language model and their limits. A small local server stands in for Google's."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from langchain_core.messages import HumanMessage

from src.agent import model
from src.agent.agent import MSMERAGAgent
from src.agent.model import CallLimiter, ModelUnavailable, ask_model, get_model
from src.agent.tools import LookUpForm

QUESTION = [HumanMessage("How do I get a loan?")]


class FakeClock:
    """Time that only moves when something sleeps."""

    def __init__(self):
        self.now = 1000

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


@pytest.fixture
def clock(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(model, "time", clock)
    return clock


# ── The limits for a minute and an hour ────────────────────────────
def test_one_question_does_not_wait(clock):
    limiter = CallLimiter(per_hour=100, per_minute=10, longest_wait=60)
    for _ in range(9):  # More than any question takes
        limiter.wait_for_turn()
    assert clock.now == 1000


def test_no_minute_has_too_many_calls(clock):
    limiter = CallLimiter(per_hour=100, per_minute=3, longest_wait=61)
    times = []
    for pause in (0, 20, 0, 0, 0, 0, 70, 0):
        clock.now += pause
        limiter.wait_for_turn()
        times.append(clock.now)
    assert times == [1000, 1020, 1020, 1061, 1081, 1081, 1151, 1151]
    assert all(later - earlier > 60 for earlier, later in zip(times, times[3:]))


def test_calls_stop_at_the_hourly_cap(clock):
    limiter = CallLimiter(per_hour=2, per_minute=10, longest_wait=60)
    limiter.wait_for_turn()
    limiter.wait_for_turn()
    with pytest.raises(ModelUnavailable) as error:
        limiter.wait_for_turn()
    assert error.value.problem == "limit"

    clock.now += 3600
    limiter.wait_for_turn()


def test_a_long_queue_is_turned_away(clock, monkeypatch):
    waits = []
    monkeypatch.setattr(clock, "sleep", waits.append)  # Everyone asks at the same moment
    limiter = CallLimiter(per_hour=100, per_minute=2, longest_wait=61)
    for _ in range(4):
        limiter.wait_for_turn()
    assert waits == [0, 0, 61, 61]
    with pytest.raises(ModelUnavailable) as error:
        limiter.wait_for_turn()
    assert error.value.problem == "busy"


# ── Replies and failures, through Google's own client library ──────
@pytest.fixture
def server(monkeypatch):
    """
    Answers as Gemini would. A test sets status, text and delay to choose how, or parts for several
    replies in a row. asked has what it was sent.
    """
    class Server(HTTPServer):
        status, text, delay, calls, parts, asked = 200, "Hello", 0, 0, None, None

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.server.calls += 1
            self.server.asked.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            time.sleep(self.server.delay)
            if self.server.status == 200:
                part = self.server.parts.pop(0) if self.server.parts else {"text": self.server.text}
                body = {"candidates": [{"content": {"role": "model", "parts": [part]}}]}
            else:
                body = {"error": {"code": self.server.status, "message": self.server.text or "secret detail", "status": "FAILED"}}
            try:
                self.send_response(self.server.status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(body).encode())
            except OSError:
                pass  # The client stopped waiting

        def log_message(self, *args):
            pass

    server = Server(("127.0.0.1", 0), Handler)
    server.asked = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(model, "LOCAL_MODEL", "")
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setattr(model, "limiter", CallLimiter(per_hour=100, per_minute=100, longest_wait=0))
    yield server
    server.shutdown()
    server.server_close()


def test_reply(server):
    server.text = "  Visit your bank.\n"
    assert ask_model(get_model(), QUESTION).text.strip() == "Visit your bank."


@pytest.mark.parametrize("status, text, problem", [
    (429, "", "limit"),
    (400, "API key not valid. Please pass a valid API key.", "bad key"),
    (401, "", "bad key"),
    (403, "Your API key was reported as leaked. Please use another API key.", "bad key"),
    (400, "", "error"),
    (500, "", "error"),
    (200, " ", "error"),  # Gemini can reply with nothing, for example when it blocks a question
])
def test_failures(server, status, text, problem):
    server.status, server.text = status, text
    with pytest.raises(ModelUnavailable) as error:
        ask_model(get_model(), QUESTION)
    assert error.value.problem == problem
    assert server.calls == 1  # A failed call isn't repeated, which would use up more of the limit


def test_a_call_that_hangs_is_given_up(server, monkeypatch):
    monkeypatch.setattr(model, "TIME_LIMIT", 1)
    server.delay = 3
    started = time.monotonic()
    with pytest.raises(ModelUnavailable) as error:
        ask_model(get_model(), QUESTION)
    assert error.value.problem == "error"
    assert time.monotonic() - started < 2.5


def test_a_form(server):
    server.text = json.dumps({"about": "rules", "search": "late fee", "report": "none", "from_month": "", "to_month": ""})
    assert ask_model(get_model(), QUESTION, LookUpForm).search == "late fee"

    server.text = "I'd look for the late fee."
    with pytest.raises(ModelUnavailable) as error:
        ask_model(get_model(), QUESTION, LookUpForm)
    assert error.value.problem == "error"


def test_the_agent_in_geminis_own_format(server, sample_db):
    """The only test that sends the agent's messages and tools through Google's library"""
    server.parts = [
        {"functionCall": {"name": "read_report", "args": {"report": "spending_by_category"}}},
        {"text": "Supplier payments, ₹18,42,753 [Source 1]."},
        {"text": "YES"},
    ]
    result = MSMERAGAgent("BIZ001", search_engine=object(), db_path=sample_db).answer("What's my biggest expense?")
    assert (result["answer"], result["grounded"]) == ("Supplier payments, ₹18,42,753 [Source 1].", True)

    tools = {tool["name"]: tool for tool in server.asked[0]["tools"][0]["functionDeclarations"]}
    assert "spending_by_category" in tools["read_report"]["parameters"]["properties"]["report"]["enum"]
    reply = server.asked[1]["contents"][-1]["parts"][0]["functionResponse"]
    assert reply["name"] == "read_report" and "| Supplier Payment | ₹18,42,753 |" in str(reply["response"])
    assert "tools" not in server.asked[2]  # The check only reads


def test_gemini_accepts_a_look_up_that_it_did_not_choose_itself(server, sample_db):
    """Gemini 3 signs its look-ups, and refuses one without a signature unless this word is there in its place"""
    form = {"about": "own figures", "search": "", "report": "spending_by_category", "from_month": "", "to_month": ""}
    server.parts = [{"text": "Probably rent."}, {"text": json.dumps(form)},
                    {"text": "Supplier payments, ₹18,42,753 [Source 1]."}, {"text": "YES"}]
    result = MSMERAGAgent("BIZ001", search_engine=object(), db_path=sample_db).answer("Where does the money go?")
    assert (result["answer"], result["grounded"]) == ("Supplier payments, ₹18,42,753 [Source 1].", True)
    look_up, found = server.asked[2]["contents"][1:]
    assert look_up["role"] == "model" and look_up["parts"][0]["functionCall"]["name"] == "read_report"
    assert look_up["parts"][0]["thoughtSignature"] == "skip_thought_signature_validator"
    assert "Supplier Payment" in str(found["parts"][0]["functionResponse"])
    assert "Probably rent" not in str(server.asked[2])


def test_no_key(monkeypatch):
    monkeypatch.setattr(model, "LOCAL_MODEL", "")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert get_model() is None
    with pytest.raises(ModelUnavailable) as error:
        ask_model(None, QUESTION)
    assert error.value.problem == "no key"


def test_a_local_model_has_no_limits_and_needs_no_key(monkeypatch):
    class Used:
        def wait_for_turn(self):
            raise AssertionError("The limits are for Gemini's free tier")

    class Reply:
        text, tool_calls = "Visit your bank.", []

    monkeypatch.setattr(model, "LOCAL_MODEL", "qwen3.5:4b")
    monkeypatch.setattr(model, "limiter", Used())
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert get_model().model == "qwen3.5:4b"
    assert ask_model(type("Model", (), {"invoke": lambda self, messages: Reply()})(), QUESTION).text == "Visit your bank."
