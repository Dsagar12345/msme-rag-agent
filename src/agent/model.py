# src/agent/model.py
"""The only place that calls a language model: Gemini, or a model on this computer.

The dashboard and the API can be open to anyone, and every Gemini call uses the same key. So all
calls go through ask_model(), which makes only so many in a minute and in an hour, and gives up on a
call that hangs. A local model costs nothing, so it has no such limits.
"""
import os
import threading
import time
from collections import deque

from dotenv import load_dotenv
from langchain_core.exceptions import ModelAuthenticationError, ModelPermissionDeniedError, ModelRateLimitError

load_dotenv()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
CALLS_PER_HOUR = int(os.getenv("GEMINI_CALLS_PER_HOUR", "60"))  # An answer takes three or more
CALLS_PER_MINUTE = int(os.getenv("GEMINI_CALLS_PER_MINUTE", "10"))  # The free tier has a limit for this too
LONGEST_WAIT = 65       # Seconds a call may wait for its turn, which is a bit more than the minute
TIME_LIMIT = 30         # Seconds Gemini has to reply

# A model in Ollama, such as qwen3.5:4b. If it is set, nothing is sent to Gemini.
LOCAL_MODEL = os.getenv("LOCAL_MODEL", "")
LOCAL_TIME_LIMIT = 900  # Without a graphics card, a long answer takes minutes
LOCAL_MEMORY = 12288    # How much a local model can read at once, in tokens
LONGEST_REPLY = 600     # And how much it can write. Small ones sometimes don't find an end by themselves


class ModelUnavailable(Exception):
    """There is no reply from the model.

    problem says why, in a word that is safe to act on and show: "no key", "bad key", "limit", "busy"
    or "error". The message has the details, which belong in the logs and not on a visitor's screen.
    """

    def __init__(self, problem: str, details: str):
        super().__init__(details)
        self.problem = problem


class CallLimiter:
    """Caps how many calls go out in a minute and in an hour, whoever makes them. One over the minute's limit waits."""

    def __init__(self, per_hour: int, per_minute: int, longest_wait: float):
        self.per_hour = per_hour
        self.per_minute = per_minute
        self.longest_wait = longest_wait
        self._turns = deque()  # When each call of the last hour went out, or is due to
        self._lock = threading.Lock()

    def wait_for_turn(self):
        with self._lock:
            now = time.monotonic()
            while self._turns and self._turns[0] <= now - 3600:
                self._turns.popleft()
            if len(self._turns) >= self.per_hour:
                raise ModelUnavailable("limit", f"This app has made its {self.per_hour} Gemini calls for the hour")

            # A minute after the call that is this many back, and a second more, in case that one was slow to arrive
            turn = max(now, self._turns[-self.per_minute] + 61) if len(self._turns) >= self.per_minute else now
            if turn - now > self.longest_wait:
                raise ModelUnavailable("busy", "Too many questions are already waiting for Gemini")
            self._turns.append(turn)
        time.sleep(turn - now)


limiter = CallLimiter(CALLS_PER_HOUR, CALLS_PER_MINUTE, LONGEST_WAIT)


def get_model():
    """The chat model, or None if there is no Gemini key and no local model. Search works without one."""
    if LOCAL_MODEL:
        from langchain_ollama import ChatOllama

        return ChatOllama(model=LOCAL_MODEL, temperature=0, reasoning=False, num_ctx=LOCAL_MEMORY,
                          num_predict=LONGEST_REPLY, client_kwargs={"timeout": LOCAL_TIME_LIMIT})
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return None
    from langchain_google_genai import ChatGoogleGenerativeAI

    # One try for each call. LangChain's default is six, and each would count towards the free limit.
    return ChatGoogleGenerativeAI(model=GEMINI_MODEL, api_key=api_key, timeout=TIME_LIMIT, max_retries=1,
                                  max_output_tokens=4 * LONGEST_REPLY)


def ask_model(model, messages: list, form=None):
    """
    The model's reply: text, or the tools it wants to use. With a form, which is a Pydantic class, it
    has to fill that in, and the reply is the form. Raises ModelUnavailable if there is no reply.
    """
    if model is None:
        raise ModelUnavailable("no key", "GEMINI_API_KEY is not set")

    if not LOCAL_MODEL:
        limiter.wait_for_turn()
    try:
        reply = (model.with_structured_output(form) if form else model).invoke(messages)
    except Exception as error:
        problem = "limit" if isinstance(error, ModelRateLimitError) else "error"
        # For a mistyped key, Google says 400 instead of 401
        if isinstance(error, (ModelAuthenticationError, ModelPermissionDeniedError)) or "API key not valid" in str(error):
            problem = "bad key"
        raise ModelUnavailable(problem, f"{type(error).__name__}: {error}") from error
    if reply is None or (not form and not reply.tool_calls and not reply.text.strip()):
        raise ModelUnavailable("error", "The model sent back an empty reply")
    return reply
