# tests/test_dashboard.py
"""Runs the real dashboard without a browser. A fake agent stands in for the search and the AI model."""
import json
from contextlib import closing

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src.agent import agent as agent_module
from src.agent import figures
from src.api.main import MODEL_PROBLEMS
from src.dashboard import ask_tab
from src.dashboard.formatting import ordinal, plain, rupees, short_rupees, with_rupee_signs
from src.data_pipeline.generate_synthetic_data import generate_all_data
from src.database import db

PASSAGE = {
    "text": "12. Availability of the loan\nMUDRA loans are given\nthrough banks.\n\nAlso by NBFCs.",
    "metadata": {"source_file": "gst_concept_guide.pdf"},
    "meaning_rank": 1, "keyword_rank": 3,
}
ANSWER = {"answer": "Visit your bank [Source 1].", "looked_up": ["Searched the documents for “MUDRA loan application”"],
          "passages": [PASSAGE], "grounded": True, "doubts": []}


class FakeAgent:
    questions = []
    result = ANSWER

    def __init__(self, business_id, search_engine):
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
    monkeypatch.delenv("LOCAL_MODEL", raising=False)
    monkeypatch.setattr(ask_tab, "load_search", lambda: None)
    monkeypatch.setattr(ask_tab, "saved_answers", {}.copy)
    monkeypatch.setattr(agent_module, "MSMERAGAgent", FakeAgent)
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


def test_old_sample_data_is_made_again(app):
    with closing(db.sqlite3.connect(db.DB_PATH)) as connection, connection:
        connection.execute("PRAGMA user_version = 1")
    st.cache_resource.clear()
    assert not app.run().exception
    db.connect().close()


def test_every_tab_shows_its_content(app):
    page = text(app)
    assert "What happens when you ask" in page
    assert "23 of 24 returns filed on time" in page
    assert "Three tables in a SQLite database" in page
    assert "Rs " not in page and "₹1,03,696" in page


def test_the_page_gives_the_real_number_of_passages(app):
    with open("data/processed/knowledge_base_chunks.json", encoding="utf-8") as file:
        assert f"rules from {len(json.load(file))} passages" in text(app)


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


def test_the_reader_sees_what_the_agent_did(app):
    page = ask(app, "How do I apply for a MUDRA loan?")
    assert '<ol class="looked-up"><li>Searched the documents for “MUDRA loan application”</li></ol>' in page


def test_own_figures_are_shown_as_a_table_with_its_sql(app, monkeypatch):
    report = figures.read_report("BIZ001", "spending_by_category")
    monkeypatch.setattr(FakeAgent, "result", {
        "answer": "Supplier payments, ₹18,42,753 [Source 1].", "looked_up": ["Read “Spending by category”"],
        "passages": [report], "grounded": True, "doubts": []})
    tables = len(app.dataframe)
    page = ask(app, "What's my biggest expense?")
    assert len(app.dataframe) == tables + 1
    assert '<p class="passage">Total: spent ₹54,31,695.</p>' in page
    assert "| Supplier Payment |" not in page
    assert any("-- Where the money went" in code.value for code in app.code)


def test_every_problem_has_its_words_here_and_in_the_api():
    assert set(ask_tab.PROBLEMS) == set(MODEL_PROBLEMS)


def test_amounts_come_first_where_there_is_little_room():
    payments = figures.read_bank_entries("BIZ001", "out", "Rent")["table"]
    assert list(ask_tab.amounts_first(payments).columns) == ["txn_date", "money_out", "balance", "description", "category"]
    late = figures.read_report("BIZ001", "filing_record")["table"]
    assert list(ask_tab.amounts_first(late).columns) == list(late.columns)


def test_figures_without_a_table_are_shown_as_text(app, monkeypatch):
    sources = [figures.calculate("2 * 3"), figures.read_health("BIZ001")]
    monkeypatch.setattr(FakeAgent, "result", {**ANSWER, "answer": "6 [Source 1].", "passages": sources})
    page = ask(app, "What is 2 * 3?")
    assert "2 * 3 = 6.00" in page and "Financial health: " in page


def test_sources_the_answer_does_not_use_come_last(app, monkeypatch):
    other = {**PASSAGE, "metadata": {"source_file": "mudra_scheme_guide.pdf"}}
    monkeypatch.setattr(FakeAgent, "result", {**ANSWER, "answer": "Visit your bank [Source 2, 3].",
                                              "passages": [other, PASSAGE, PASSAGE]})
    page = ask(app, "How do I apply for a MUDRA loan?")
    assert [expander.label[:5] for expander in app.expander] == ["**2.*", "**3.*", "**1.*"]
    assert ":gray[Also looked at]" in page
    assert "rose to ₹20 lakh" not in page  # The warning about an old source that nobody cited


def test_a_question_that_is_not_its_job_has_no_sources_and_no_stamp(app, monkeypatch):
    monkeypatch.setattr(FakeAgent, "result", {"answer": "I can help with tax and loans.", "outside": True, "looked_up": [],
                                              "passages": [], "grounded": None, "doubts": []})
    page = ask(app, "Who will win the next IPL?")
    assert "I can help with tax and loans." in page
    assert "Sources" not in page and "Not checked" not in page


@pytest.mark.parametrize("grounded, label", [(False, "Not fully backed"), (None, "Not checked")])
def test_unconfirmed_answers_say_so(app, monkeypatch, grounded, label):
    monkeypatch.setattr(FakeAgent, "result", {**ANSWER, "grounded": grounded})
    page = ask(app, "How do I apply for a MUDRA loan?")
    assert label in page
    assert "Backed by its sources" not in page


def test_what_is_not_backed_is_named(app, monkeypatch):
    monkeypatch.setattr(FakeAgent, "result", {**ANSWER, "grounded": False, "doubts": ["₹19,42,753", "<b>rent</b>"]})
    page = ask(app, "What's my biggest expense?")
    assert '<ul class="doubts"><li>₹19,42,753</li><li>&lt;b&gt;rent&lt;/b&gt;</li></ul>' in page


@pytest.mark.parametrize("problem, message", [
    ("limit", "free limit on written answers is used up"),
    ("busy", "Several people are asking at once"),
    ("error", "The AI didn't respond"),
    ("no key", "no AI model"),
    ("unbacked", "didn't find anywhere, so it isn't shown"),
])
def test_the_sources_are_shown_without_an_answer(app, monkeypatch, problem, message):
    monkeypatch.setattr(FakeAgent, "result", {**ANSWER, "answer": None, "looked_up": [], "grounded": None,
                                              "error": True, "problem": problem})
    page = ask(app, "How do I apply for a MUDRA loan?")
    assert message in page
    assert "MUDRA loans are given through banks" in page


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
