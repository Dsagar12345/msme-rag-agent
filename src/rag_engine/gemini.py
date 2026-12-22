# src/rag_engine/gemini.py
"""The only place that calls Gemini.

The dashboard and the API can be open to anyone, and every call uses the same key. So all calls
go through ask_gemini(), which keeps them a few seconds apart, stops at a set number an hour, and
gives up on a call that hangs.
"""
import os
import threading
import time
from collections import deque

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
CALLS_PER_HOUR = int(os.getenv("GEMINI_CALLS_PER_HOUR", "60"))  # An answer takes two or three calls
SECONDS_APART = 5       # The free tier limits the number of calls in a minute
LONGEST_WAIT = 30       # Seconds a question may wait for its turn
TIME_LIMIT = 30         # Seconds Gemini has to reply


class GeminiUnavailable(Exception):
    """There is no reply from Gemini.

    problem says why, in a word that is safe to act on and show: "no key", "limit", "busy" or
    "error". The message has the details, which belong in the logs and not on a visitor's screen.
    """

    def __init__(self, problem: str, details: str):
        super().__init__(details)
        self.problem = problem


class CallLimiter:
    """Keeps calls apart and caps how many go out in an hour, whoever makes them."""

    def __init__(self, per_hour: int, seconds_apart: float, longest_wait: float):
        self.per_hour = per_hour
        self.seconds_apart = seconds_apart
        self.longest_wait = longest_wait
        self._turns = deque()  # When each call of the last hour went out, or is due to
        self._lock = threading.Lock()

    def wait_for_turn(self):
        with self._lock:
            now = time.monotonic()
            while self._turns and self._turns[0] <= now - 3600:
                self._turns.popleft()
            if len(self._turns) >= self.per_hour:
                raise GeminiUnavailable("limit", f"This app has made its {self.per_hour} Gemini calls for the hour")

            turn = max(now, self._turns[-1] + self.seconds_apart) if self._turns else now
            if turn - now > self.longest_wait:
                raise GeminiUnavailable("busy", "Too many questions are already waiting for Gemini")
            self._turns.append(turn)
        time.sleep(turn - now)


limiter = CallLimiter(CALLS_PER_HOUR, SECONDS_APART, LONGEST_WAIT)


def get_gemini_client():
    """The Gemini client, or None if no key is set. Search still works without one."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return None
    return genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=TIME_LIMIT * 1000))


def ask_gemini(client, prompt: str) -> str:
    """Gemini's reply to a prompt. Raises GeminiUnavailable if there isn't one."""
    if client is None:
        raise GeminiUnavailable("no key", "GEMINI_API_KEY is not set")

    limiter.wait_for_turn()
    try:
        reply = client.models.generate_content(model=GEMINI_MODEL, contents=prompt).text
    except Exception as error:
        problem = "limit" if getattr(error, "code", None) == 429 else "error"
        raise GeminiUnavailable(problem, f"{type(error).__name__}: {error}") from error
    if not reply or not reply.strip():
        raise GeminiUnavailable("error", "Gemini sent back an empty reply")
    return reply.strip()
