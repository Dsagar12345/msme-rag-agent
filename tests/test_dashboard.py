# tests/test_dashboard.py
"""Runs the real dashboard without a browser. A fake agent stands in for search and Gemini."""
import json

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src.dashboard import ask_tab
from src.dashboard.formatting import ordinal, plain, rupees, short_rupees, with_rupee_signs
from src.data_pipeline.generate_synthetic_data import generate_all_data
from src.database import db
from src.rag_engine import rag_agent

PASSAGE = {
    "text": "12. Availability of the loan\nMUDRA loans are given\nthrough banks.\n\nAlso by NBFCs.",
    "metadata": {"source_file": "gst_concept_guide.pdf"},
    "meaning_rank": 1, "keyword_rank": 3,
}
GST_RETURN = {
    "text": "GST Return for Sharma Textile Traders. Taxable value: Rs 491,055.",
    "metadata": {"source_file": "GST return 12-2023", "data_type": "gst_return", "period": "12-2023"},
}
ANSWER = {"answer": "Visit your bank [Source 1].", "category": "scheme", "passages": [PASSAGE], "grounded": True}


class FakeAgent:
    questions = []
    result = ANSWER

    def __init__(self, business_id, **components):
        self.business_id = business_id

    def answer(self, question, on_step=None):
        on_step("Searching the documents")
        self.questions.append((self.business_id, question))
        return dict(self.result)


@pytest.fixture
def app(monkeypatch):
    if not db.DB_PATH.exists():
        generate_all_data()
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(ask_tab, "load_search", dict)
    monkeypatch.setattr(ask_tab, "saved_answers", {}.copy)
    monkeypatch.setattr(rag_agent, "MSMERAGAgent", FakeAgent)
    monkeypatch.setattr(FakeAgent, "questions", [])
    monkeypatch.setattr(FakeAgent, "result", ANSWER)
    app = AppTest.from_file("../streamlit_app.py", default_timeout=60).run()
    assert not app.exception
    return app


def text(app) -> str:
    """Everything written on the page."""
    parts = [element.value for kind in ("markdown", "subheader", "caption", "info") for element in app.get(kind)]
    parts += [element.proto.body for element in app.get("html")]
    return "\n".join(parts)


def ask(app, question):
    app.text_input(key="question").set_value(question)
    app.button[0].click().run()
    assert not app.exception
    return text(app)


def test_every_tab_shows_its_content(app):
    page = text(app)
    assert "What happens when you ask" in page
    assert "23 of 24 returns filed on time" in page
    assert "Three tables in a SQLite database" in page
    assert "Rs " not in page and "₹1,03,696" in page


def test_the_page_gives_the_real_number_of_passages(app):
    with open("data/processed/knowledge_base_chunks.json", encoding="utf-8") as file:
        assert f"Searches {len(json.load(file))} passages" in text(app)


def test_switching_business_changes_the_figures(app):
    app.button_group[0].set_value("BIZ002").run()
    assert not app.exception
    assert "Electronics Retail business in Gujarat" in text(app)
    assert "20 of 24 returns filed on time" in text(app)


def test_answer_is_shown_with_its_sources(app):
    page = ask(app, "How do I apply for a MUDRA loan?")
    assert FakeAgent.questions == [("BIZ001", "How do I apply for a MUDRA loan?")]
    assert "Visit your bank [Source 1]." in page
    assert "Backed by its sources" in page
    assert "January 2018" in page  # The reader is told that this source is old
    assert '<p class="passage-heading">12. Availability of the loan</p>' in page
    assert '<p class="passage">MUDRA loans are given through banks.</p><p class="passage">Also by NBFCs.</p>' in page
    assert "Found 1st by meaning, 3rd by keywords" in page


def test_a_passage_can_be_found_by_meaning_alone(app, monkeypatch):
    monkeypatch.setattr(FakeAgent, "result", {**ANSWER, "passages": [{**PASSAGE, "keyword_rank": None}]})
    assert "Found 1st by meaning</p>" in ask(app, "मुद्रा लोन कौन ले सकता है?")


def test_own_figures_are_shown_as_a_source(app, monkeypatch):
    monkeypatch.setattr(FakeAgent, "result", {**ANSWER, "category": "financial", "passages": [GST_RETURN, PASSAGE]})
    page = ask(app, "What was my revenue last month?")
    assert "Took this business's latest GST returns from the database" in page
    assert "Taxable value: ₹4,91,055." in page
    assert "Taken straight from the database" in page


@pytest.mark.parametrize("grounded, label", [(False, "Not fully backed"), (None, "Not checked")])
def test_unconfirmed_answers_say_so(app, monkeypatch, grounded, label):
    monkeypatch.setattr(FakeAgent, "result", {**ANSWER, "grounded": grounded})
    page = ask(app, "How do I apply for a MUDRA loan?")
    assert label in page
    assert "Backed by its sources" not in page


@pytest.mark.parametrize("problem, message", [
    ("limit", "free limit on written answers is used up"),
    ("busy", "Several people are asking at once"),
    ("error", "Gemini didn't respond"),
    ("no key", "no Gemini key"),
])
def test_the_sources_are_shown_without_an_answer(app, monkeypatch, problem, message):
    monkeypatch.setattr(FakeAgent, "result", {**ANSWER, "answer": "Could not generate an answer.",
                                              "grounded": None, "error": True, "problem": problem})
    page = ask(app, "How do I apply for a MUDRA loan?")
    assert message in page
    assert "MUDRA loans are given through banks" in page
    assert "Could not generate an answer" not in page


def test_answers_and_questions_cannot_load_pictures(app, monkeypatch):
    """A picture on another site would tell that site who is reading the page."""
    picture = "![](https://example.com/a.png)"
    monkeypatch.setattr(FakeAgent, "result", {**ANSWER, "answer": f"Visit your bank. {picture}"})
    page = ask(app, f"How do I get a loan? {picture}")
    assert "![" not in page
    assert page.count("example") == 2


def test_visitors_never_see_error_details():
    assert st.get_option("client.showErrorDetails") == "none"


@pytest.mark.parametrize("question", ["", "  ", "hi"])
def test_very_short_questions_are_ignored(app, question):
    ask(app, question)
    assert FakeAgent.questions == []


# ── Money the Indian way ───────────────────────────────────────────
@pytest.mark.parametrize("amount, expected", [
    (0, "₹0"), (999, "₹999"), (1000, "₹1,000"), (103696.4, "₹1,03,696"),
    (12345678, "₹1,23,45,678"), (-7421, "-₹7,421"), (float("nan"), ""),
])
def test_rupees(amount, expected):
    assert rupees(amount) == expected


def test_short_rupees():
    assert [short_rupees(n) for n in (85000, 1843211, 11153712)] == ["₹85,000", "₹18.4 lakh", "₹1.1 crore"]


def test_amounts_inside_sentences():
    assert with_rupee_signs("revenue of Rs 491,055, up to Rs 5 Lakh") == "revenue of ₹4,91,055, up to ₹5 Lakh"


def test_ordinal():
    assert [ordinal(n) for n in (1, 2, 3, 4, 11, 12, 13, 21, 22, 25)] == [
        "1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd", "25th"]


def test_plain_text_is_not_read_as_markdown():
    assert plain("5*3 = $15 :red[x]") == r"5\*3 \= \$15 \:red\[x\]"
