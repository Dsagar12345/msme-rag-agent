# tests/test_evaluation.py
"""Checks the questions the search is scored on, and the scoring. No model download is needed."""
import json
from pathlib import Path

import pytest

from evaluation.evaluate_search import FIELDS, MINIMUM, evaluate, has_answer, load_questions, report
from src.rag_engine.documents import DOCUMENTS
from src.rag_engine.query_classifier import QueryClassifier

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
    assert [question for question in asked if QueryClassifier().classify(question) == "financial"] == []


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
