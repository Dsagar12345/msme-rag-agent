# evaluation/evaluate_search.py
"""Checks how often the search finds the passage that answers a question.

Run it from the project folder. It needs no Gemini key.

    python evaluation/evaluate_search.py            shows the scores and the questions it missed
    python evaluation/evaluate_search.py --check    also fails if a score is below its minimum

The questions are in questions.json. "answer" names the document that has the answer, and some
words that only a passage with the answer contains. A question can also be there in Hindi, written
in English letters ("hinglish") and in Hindi script ("hindi").
"""
import json
import os
import sys
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

QUESTIONS_FILE = Path(__file__).parent / "questions.json"

# The lowest share of questions that may be found. A little below the scores on 23 December 2026
# (95%, 89% and 82%), because the model rounds slightly differently on other processors.
MINIMUM = {"English": 0.90, "Hinglish": 0.75, "Hindi": 0.70}
FIELDS = {"English": "question", "Hinglish": "hinglish", "Hindi": "hindi"}


def load_questions() -> list:
    return json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))


def has_answer(passage: dict, answer: dict) -> bool:
    """True if the passage is from a document with the answer, and has the words to look for"""
    text = " ".join(passage["text"].split()).lower()
    phrases = answer.get(passage["metadata"]["source_file"], [])
    return any(phrase.lower() in text for phrase in phrases)


def evaluate(search, questions: list) -> dict:
    """
    Asks every question in every language it is in. search takes a question and returns passages.
    The result has the place of the first passage with the answer for each question, or None.
    """
    places = {language: {} for language in FIELDS}
    for item in questions:
        for language, field in FIELDS.items():
            if field in item:
                found = [has_answer(passage, item["answer"]) for passage in search(item[field])]
                places[language][item[field]] = found.index(True) + 1 if True in found else None
    return places


def report(places: dict) -> str:
    lines = ["| Language | Questions | Answer found | In first place |", "|---|---|---|---|"]
    for language, asked in places.items():
        found = [place for place in asked.values() if place]
        lines.append(f"| {language} | {len(asked)} | {len(found)} ({len(found) / len(asked):.0%}) "
                     f"| {found.count(1)} |")
    missed = [question for asked in places.values() for question, place in asked.items() if not place]
    return "\n".join(lines + ["", "Missed:"] + [f"- {question}" for question in missed]) + "\n"


def main():
    from src.rag_engine.hybrid_search import HybridSearchEngine
    from src.rag_engine.vector_store import build_vector_store

    engine = HybridSearchEngine(build_vector_store())
    # Five passages, because that's how many the agent gives Gemini
    places = evaluate(lambda question: engine.hybrid_search(question, n_results=5), load_questions())
    text = report(places)
    print(f"\n{text}")
    if os.getenv("GITHUB_STEP_SUMMARY"):  # Shows the table on the page of the GitHub Actions run
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
            summary.write(f"## Search quality\n\n{text}")

    if "--check" in sys.argv:
        too_low = [
            f"{language}: {share:.0%} found, and the minimum is {MINIMUM[language]:.0%}"
            for language, asked in places.items()
            if (share := sum(place is not None for place in asked.values()) / len(asked)) < MINIMUM[language]
        ]
        if too_low:
            sys.exit("The search got worse. " + ". ".join(too_low))


if __name__ == "__main__":
    main()
