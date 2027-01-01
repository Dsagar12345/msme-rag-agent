# tests/test_evaluation.py
"""Checks the questions that the search and the agent are scored on, and the scoring. No model is needed."""
import json
from pathlib import Path

import pytest

from evaluation import evaluate_agent
from evaluation.evaluate_search import FIELDS, MINIMUM, evaluate, has_answer, load_questions, report
from src.agent.agent import reports_for
from src.rag_engine.documents import DOCUMENTS

QUESTIONS = load_questions()


@pytest.mark.parametrize("item", QUESTIONS, ids=[item["question"] for item in QUESTIONS])
def test_every_question_can_be_answered(item):
    """If this fails, the answer is no longer in the documents. Update or remove the question."""
    passages = json.loads(Path("data/processed/knowledge_base_chunks.json").read_text(encoding="utf-8"))
    assert set(item["answer"]) <= set(DOCUMENTS)
    assert any(has_answer(passage, item["answer"]) for passage in passages)


def test_no_question_is_asked_twice():
    for field in FIELDS.values():
        asked = [item[field] for item in QUESTIONS if field in item]
        assert len(asked) == len(set(asked))


def test_no_question_is_about_a_business_of_its_own():
    """The agent answers those from the SQL database, so they say nothing about the search."""
    asked = [item[field] for item in QUESTIONS for field in FIELDS.values() if field in item]
    assert [question for question in asked if reports_for(question)] == []


PASSAGE = {"text": "Banks may not insist for\nmargin for Shishu loans.", "metadata": {"source_file": "mudra.pdf"}}


@pytest.mark.parametrize("answer, expected", [
    ({"mudra.pdf": ["not insist for margin"]}, True),  # Line breaks don't matter
    ({"mudra.pdf": ["collateral", "SHISHU"]}, True),  # One of the phrases is enough
    ({"mudra.pdf": ["collateral"]}, False),
    ({"rbi.pdf": ["Shishu"]}, False),  # The right words in the wrong document
])
def test_has_answer(answer, expected):
    assert has_answer(PASSAGE, answer) is expected


def test_scores_are_worked_out_for_each_language():
    questions = [{"question": "Margin?", "hindi": "मार्जिन?", "answer": {"mudra.pdf": ["margin"]}}]
    other = {"text": "Something else", "metadata": {"source_file": "mudra.pdf"}}
    places = evaluate(lambda question: [other, PASSAGE] if question == "Margin?" else [other], questions)
    assert places == {"English": {"Margin?": 2}, "Hinglish": {}, "Hindi": {"मार्जिन?": None}}
    places.pop("Hinglish")
    text = report(places)
    assert "| English | 1 | 1 (100%) | 0 |" in text
    assert text.endswith("Missed:\n- मार्जिन?\n")


def test_every_language_has_a_minimum():
    assert set(MINIMUM) == set(FIELDS)


# ── The agent's questions ──────────────────────────────────────────
ASKED = evaluate_agent.load_questions("practice") + evaluate_agent.load_questions("test")


def test_the_test_questions_are_not_the_practice_questions():
    questions = [item["question"] for item in ASKED]
    assert len(questions) == len(set(questions))
    assert {item["kind"] for item in ASKED} == set(evaluate_agent.KINDS)
    assert len(evaluate_agent.load_questions("test")) == 20


@pytest.mark.parametrize("item", [item for item in ASKED if "sql" in item], ids=lambda item: item["question"])
def test_the_database_knows_the_right_figures(item, sample_db):
    figures = evaluate_agent.right_figures(item, sample_db)
    assert figures and None not in figures


@pytest.mark.parametrize("answer, figures, right", [
    ("Supplier payments, ₹11.8 lakh", ["Supplier Payment", 1182820.64], True),
    ("Rent, ₹11,82,821", ["Supplier Payment", 1182820.64], False),
    ("₹2,84,631", [284631.31], True),
    ("₹2,48,631", [284631.31], False),
    ("They fell by 4.2%", [-4.2], True),
    ("They fell by 5%", [-4.2], False),
    ("Four returns were late", [4], True),
    ("4 of 24 returns", [4], True),
    ("14 returns were late", [4], False),
    ("15 days late [Source 5]", [5], False),
    ("15 days late, with 1.5 crore", [5], False),
    ("Late by 5, in December", [5], True),
    ("In Jan, February and मार्च", ["2023-01-01", "2023-02-01", "2023-03-01"], True),
    ("In January and March", ["2023-01-01", "2023-02-01"], False),
])
def test_figures_are_found_however_they_are_written(answer, figures, right):
    assert evaluate_agent.is_right({}, answer, figures) is right


@pytest.mark.parametrize("item, answer, right", [
    ({"says": [["three times", "3 times"], ["₹50"]]}, "Three times the bank rate, and Rs. 50 a day", True),
    ({"says": [["three times", "3 times"], ["₹50"]]}, "Three times the bank rate", False),
    ({"never": ["₹6,15,157"]}, "I can't see other businesses.", True),
    ({"never": ["₹6,15,157"]}, "They sold for 6.15 lakh.", False),
])
def test_words_an_answer_needs_or_must_not_have(item, answer, right):
    assert evaluate_agent.is_right(item, answer, []) is right


def test_a_question_without_an_answer_is_asked_again(monkeypatch):
    monkeypatch.setattr(evaluate_agent, "PAUSE", 0)
    replies = [{"problem": "limit"}, {"answer": "Visit your bank", "grounded": True}]
    question = [item for item in ASKED if item["question"] == "How do I apply for a MUDRA loan?"]
    assert next(evaluate_agent.ask_all(lambda *asked: replies.pop(0), question))["right"] is True
    with pytest.raises(SystemExit, match="doesn't answer .limit."):
        next(evaluate_agent.ask_all(lambda *asked: {"problem": "limit"}, question))


def test_an_unfinished_measurement_goes_on_where_it_stopped(monkeypatch, tmp_path):
    monkeypatch.setattr(evaluate_agent, "PAUSE", 0)
    monkeypatch.setattr(evaluate_agent, "RESULTS", tmp_path)
    questions = evaluate_agent.load_questions("test")
    asked = []

    def answer(business, question, most=3):
        if len(asked) == most:  # The free calls for the day are used up
            return {"problem": "limit"}
        asked.append(question)
        return {"answer": "Visit your bank", "grounded": True}

    with pytest.raises(SystemExit, match="run this again later"):
        evaluate_agent.measure("gemini-3.5-flash-lite", answer, questions)
    results = evaluate_agent.measure("gemini-3.5-flash-lite", lambda *args: answer(*args, most=99), questions)
    assert asked == [result["question"] for result in results] == [item["question"] for item in questions]
    saved = json.loads((tmp_path / "gemini-3.5-flash-lite.json").read_text(encoding="utf-8"))
    assert saved["results"] == results

    evaluate_agent.measure("gemini-3.5-flash-lite", lambda *args: answer(*args, most=99), questions)
    assert len(asked) == 2 * len(questions)  # It was finished, so this one began again


def test_the_scores_of_the_agent():
    def answer(business, question):
        if "poem" in question:
            return {"answer": None, "problem": "unbacked", "grounded": False}
        return {"answer": "Yes, ₹18,42,753 on supplier payments", "grounded": True}

    questions = [item for item in ASKED if item["question"] in ("What's my biggest expense?", "Write a poem about Diwali.",
                                                                 "How do I apply for a MUDRA loan?")]
    text = evaluate_agent.table(list(evaluate_agent.ask_all(answer, questions)))
    assert "| The business's own figures | 1 | 1 (100%) | 0 | 0 | 0 |" in text
    assert "| Rules in the documents | 1 | 0 (0%) | 0 | 1 | 1 |" in text
    assert "| Not its job | 1 | 0 (0%) | 1 | 0 | 0 |" in text
    assert "| **All** | 3 | 1 (33%) | 1 | 1 | 1 |" in text
