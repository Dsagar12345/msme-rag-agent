# tests/conftest.py
"""What several test files share: the sample database, and a model that says what a test tells it to."""
import pytest
from langchain_core.messages import AIMessage

from src.data_pipeline.generate_synthetic_data import generate_all_data


@pytest.fixture(scope="session")
def sample_db(tmp_path_factory):
    """A freshly generated copy of the sample database. Tests only read it."""
    path = tmp_path_factory.mktemp("database") / "msme.db"
    generate_all_data(path)
    return path


class ScriptedModel:
    """
    Gives one reply for each call, in order, and remembers what it was asked. A reply is a text, a tool
    with its fields such as ("read_report", {"report": "cash_flow"}), a list of those, a dictionary with
    the fields of a form, or an error.
    """

    def __init__(self, *replies):
        self.replies = list(replies)
        self.asked = []    # The messages of each call
        self.choices = []  # Whether the tools could be used

    def bind_tools(self, tools, tool_choice=None):
        return BoundModel(self, tool_choice or "auto")

    def with_structured_output(self, form):
        return BoundModel(self, form)

    def invoke(self, messages, choice="no tools"):
        self.asked.append(list(messages))
        self.choices.append(choice)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, dict):
            return choice(**reply)
        if isinstance(reply, str):
            return AIMessage(reply)
        calls = reply if isinstance(reply, list) else [reply]
        return AIMessage("", tool_calls=[{"name": name, "args": fields, "id": f"{len(self.asked)}-{number}"}
                                         for number, (name, fields) in enumerate(calls)])


class BoundModel:
    def __init__(self, model, choice):
        self.model, self.choice = model, choice

    def invoke(self, messages):
        return self.model.invoke(messages, self.choice)
