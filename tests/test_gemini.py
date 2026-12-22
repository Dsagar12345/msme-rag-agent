# tests/test_gemini.py
"""Tests for the limits on Gemini calls. A small local server stands in for Google's."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from src.rag_engine import gemini
from src.rag_engine.gemini import CallLimiter, GeminiUnavailable, ask_gemini, get_gemini_client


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
    monkeypatch.setattr(gemini, "time", clock)
    return clock


# ── Spacing and the hourly cap ─────────────────────────────────────
def test_calls_are_kept_apart(clock):
    limiter = CallLimiter(per_hour=100, seconds_apart=5, longest_wait=30)
    times = []
    for _ in range(3):
        limiter.wait_for_turn()
        times.append(clock.now)
    assert times == [1000, 1005, 1010]

    clock.now += 60
    limiter.wait_for_turn()
    assert clock.now == 1070  # Nothing to wait for after a quiet minute


def test_calls_stop_at_the_hourly_cap(clock):
    limiter = CallLimiter(per_hour=2, seconds_apart=5, longest_wait=30)
    limiter.wait_for_turn()
    limiter.wait_for_turn()
    with pytest.raises(GeminiUnavailable) as error:
        limiter.wait_for_turn()
    assert error.value.problem == "limit"

    clock.now += 3600
    limiter.wait_for_turn()


def test_a_long_queue_is_turned_away(clock, monkeypatch):
    waits = []
    monkeypatch.setattr(clock, "sleep", waits.append)  # Everyone asks at the same moment
    limiter = CallLimiter(per_hour=100, seconds_apart=5, longest_wait=30)
    for _ in range(7):
        limiter.wait_for_turn()
    assert waits == [0, 5, 10, 15, 20, 25, 30]
    with pytest.raises(GeminiUnavailable) as error:
        limiter.wait_for_turn()
    assert error.value.problem == "busy"


# ── Replies and failures, through Google's own client library ──────
@pytest.fixture
def server(monkeypatch):
    """Answers as Gemini would. A test sets status, text and delay to choose how."""
    class Server(HTTPServer):
        status, text, delay, calls = 200, "Hello", 0, 0

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.server.calls += 1
            self.rfile.read(int(self.headers["Content-Length"]))
            time.sleep(self.server.delay)
            if self.server.status == 200:
                body = {"candidates": [{"content": {"role": "model", "parts": [{"text": self.server.text}]}}]}
            else:
                body = {"error": {"code": self.server.status, "message": "secret detail", "status": "FAILED"}}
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
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setattr(gemini, "limiter", CallLimiter(per_hour=100, seconds_apart=0, longest_wait=0))
    yield server
    server.shutdown()
    server.server_close()


def test_reply(server):
    server.text = "  Visit your bank.\n"
    assert ask_gemini(get_gemini_client(), "How do I get a loan?") == "Visit your bank."


@pytest.mark.parametrize("status, text, problem", [
    (429, "", "limit"),
    (500, "", "error"),
    (200, " ", "error"),  # Gemini can reply with nothing, for example when it blocks a question
])
def test_failures(server, status, text, problem):
    server.status, server.text = status, text
    with pytest.raises(GeminiUnavailable) as error:
        ask_gemini(get_gemini_client(), "How do I get a loan?")
    assert error.value.problem == problem
    assert server.calls == 1  # A failed call isn't repeated, which would use up more of the limit


def test_a_call_that_hangs_is_given_up(server, monkeypatch):
    monkeypatch.setattr(gemini, "TIME_LIMIT", 1)
    server.delay = 3
    started = time.monotonic()
    with pytest.raises(GeminiUnavailable) as error:
        ask_gemini(get_gemini_client(), "How do I get a loan?")
    assert error.value.problem == "error"
    assert time.monotonic() - started < 2.5


def test_no_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert get_gemini_client() is None
    with pytest.raises(GeminiUnavailable) as error:
        ask_gemini(None, "How do I get a loan?")
    assert error.value.problem == "no key"
