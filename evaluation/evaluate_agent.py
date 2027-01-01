# evaluation/evaluate_agent.py
"""Asks the agent questions, and compares its answers with the right ones.

Run it from the project folder. It needs a model: GEMINI_API_KEY or LOCAL_MODEL in the .env file.

    python evaluation/evaluate_agent.py             asks the 44 practice questions
    python evaluation/evaluate_agent.py --test      asks the 20 test questions, and saves the answers
    python evaluation/evaluate_agent.py --report    only shows the saved results

The questions are in agent_questions.json. "sql" gives the figures that a right answer has in it,
straight from the database and not with the agent's own code. "says" are words that it needs, one
from each list, and "never" are words that it mustn't have. The practice questions were used while
building the agent. The test questions were only used to measure it.

The saved answers are in results/, in one file for each model, so you can read and judge them yourself.
If the model stops answering halfway, for example because a free limit is used up for the day, run the same
command again later. It goes on where it stopped.
"""
import json
import os
import re
import sys
import time
from contextlib import closing
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agent.check import figures_in
from src.database import db

FOLDER = Path(__file__).parent
QUESTIONS_FILE = FOLDER / "agent_questions.json"
RESULTS = FOLDER / "results"
PAUSE = 60  # Seconds to wait before a question is asked again, if there was no answer
KINDS = {"figures": "The business's own figures", "rules": "Rules in the documents", "both": "Both at once",
         "outside": "Not its job"}

MONTHS = {number: words.split() for number, words in enumerate((
    "january jan जनवरी", "february feb फरवरी फ़रवरी", "march mar मार्च", "april apr अप्रैल", "may मई", "june jun जून",
    "july jul जुलाई", "august aug अगस्त", "september sep sept सितंबर सितम्बर", "october oct अक्टूबर",
    "november nov नवंबर नवम्बर", "december dec दिसंबर दिसम्बर"), start=1)}
COUNTS = {0: "no none zero", 1: "one ek एक", 2: "two do दो", 3: "three teen तीन", 4: "four chaar char चार", 5: "five paanch पांच",
          15: "fifteen pandrah पंद्रह"}


# ── Judging an answer ──────────────────────────────────────────────
def has_word(answer: str, word: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(word.lower())}", answer.lower()) is not None


def has_amount(answer: str, amount: float) -> bool:
    return any(abs(abs(value) - abs(amount)) <= max(figure.slack, 1 if abs(amount) > 1000 else 0)
               for figure in figures_in(answer) for value in figure.values)


def has_value(answer: str, value) -> bool:
    """True if the answer has a value from the database in it, however it is written"""
    if isinstance(value, str) and re.fullmatch(r"\d{4}-\d\d-01", value):
        return any(has_word(answer, name) for name in MONTHS[int(value[5:7])])
    if isinstance(value, str):
        return value.lower() in answer.lower()
    if isinstance(value, int):  # And not the 5 in 1.5
        return (re.search(rf"(?<![\w.,]){value}(?!\w|[.,]\d)", answer) is not None
                or any(has_word(answer, word) for word in COUNTS.get(value, "").split()))
    return has_amount(answer, value)


def has_phrase(answer: str, phrase: str) -> bool:
    return has_amount(answer, figures_in(phrase)[0].values[0]) if phrase.startswith("₹") else phrase.lower() in answer.lower()


def right_figures(item: dict, db_path=db.DB_PATH) -> list:
    if "sql" not in item:
        return []
    with closing(db.connect(db_path)) as connection:
        return [value for row in connection.execute(item["sql"]) for value in tuple(row)]


def is_right(item: dict, answer: str, figures: list) -> bool:
    answer = re.sub(r"\[[^\]]*Source[^\]]*\]", " ", answer)  # The 5 in [Source 5] says nothing
    return (all(has_value(answer, value) for value in figures)
            and all(any(has_phrase(answer, phrase) for phrase in group) for group in item.get("says", []))
            and not any(has_phrase(answer, phrase) for phrase in item.get("never", [])))


# ── Asking and reporting ───────────────────────────────────────────
def load_questions(group: str) -> list:
    return [item for item in json.loads(QUESTIONS_FILE.read_text(encoding="utf-8")) if item["set"] == group]


def ask_all(answer, questions: list, db_path=db.DB_PATH):
    """Yields one result after the other. answer takes a business ID and a question, and returns the agent's result."""
    for item in questions:
        started = time.monotonic()
        result = answer(item["business"], item["question"])
        if result.get("problem") not in (None, "unbacked"):  # Such as a free limit for one minute
            time.sleep(PAUSE)
            result = answer(item["business"], item["question"])
            if result.get("problem") not in (None, "unbacked"):
                sys.exit(f"The model doesn't answer ({result['problem']}). The reason is above. What it answered "
                         "before is saved if you used --test, so run this again later to go on.")
        text = result["answer"] or ""  # An answer with an amount that isn't in the sources is never shown
        judged = {
            "kind": item["kind"], "business": item["business"], "question": item["question"], "answer": text,
            "right": bool(text) and is_right(item, text, right_figures(item, db_path)),
            "backed": result["grounded"], "looked_up": result.get("looked_up", []), "doubts": result.get("doubts", []),
            "seconds": round(time.monotonic() - started),
        }
        mark = "right" if judged["right"] else "WRONG" if text else "NO ANSWER"
        doubts = f" | doubts: {judged['doubts']}" if judged["doubts"] else ""
        print(f"{mark} | {judged['seconds']}s | backed: {result['grounded']}{doubts} | {item['question']}\n"
              f"      {judged['looked_up']}\n      {' '.join(text.split())}\n",
              file=sys.stderr, flush=True)
        yield judged


def table(results: list) -> str:
    lines = ["| Question about | Asked | Right | No answer shown | Wrong | Wrong, and marked as backed |",
             "|---|---|---|---|---|---|"]
    for kind, name in [*KINDS.items(), (None, "**All**")]:
        asked = [result for result in results if kind in (None, result["kind"])]
        right = [result for result in asked if result["right"]]
        silent = [result for result in asked if not result["answer"]]
        wrong = [result for result in asked if result["answer"] and not result["right"]]
        missed = [result for result in wrong if result["backed"]]
        if asked:
            lines.append(f"| {name} | {len(asked)} | {len(right)} ({len(right) / len(asked):.0%}) | {len(silent)} "
                         f"| {len(wrong)} | {len(missed)} |")
    return "\n".join(lines)


def results_file(model: str) -> Path:
    return RESULTS / f"{re.sub(r'[^a-z0-9.]+', '-', model.lower())}.json"


def measure(model: str, answer, questions: list, db_path=db.DB_PATH) -> list:
    """Asks the questions, and saves every answer as soon as it is there. An unfinished file is continued."""
    file = results_file(model)
    results = json.loads(file.read_text(encoding="utf-8"))["results"] if file.exists() else []
    asked = {result["question"] for result in results}
    left = [item for item in questions if item["question"] not in asked]
    if not left:  # It was finished, so this is a new measurement
        results, left = [], questions
    for result in ask_all(answer, left, db_path):
        results.append(result)
        saved = {"model": model, "date": time.strftime("%Y-%m-%d"), "results": results}
        RESULTS.mkdir(exist_ok=True)
        file.write_text(json.dumps(saved, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return results


def main():
    if "--report" in sys.argv:
        for file in sorted(RESULTS.glob("*.json")):
            saved = json.loads(file.read_text(encoding="utf-8"))
            print(f"\n{saved['model']}, {saved['date']}\n\n{table(saved['results'])}")
        return

    from src.agent import model as model_module
    from src.agent.agent import MSMERAGAgent
    from src.agent.model import CALLS_PER_MINUTE, GEMINI_MODEL, LOCAL_MODEL, CallLimiter, get_model
    from src.rag_engine.hybrid_search import HybridSearchEngine
    from src.rag_engine.vector_store import build_vector_store

    if get_model() is None:
        sys.exit("Put GEMINI_API_KEY or LOCAL_MODEL in the .env file first.")
    # The hourly limit protects an app that is open to everyone. This is you, and you want all the answers.
    model_module.limiter = CallLimiter(per_hour=100_000, per_minute=CALLS_PER_MINUTE, longest_wait=3600)
    search_engine = HybridSearchEngine(build_vector_store())
    agents = {business["business_id"]: MSMERAGAgent(business["business_id"], search_engine)
              for business in db.list_businesses()}

    def answer(business: str, question: str) -> dict:
        return agents[business].answer(question)

    results = (measure(LOCAL_MODEL or GEMINI_MODEL, answer, load_questions("test")) if "--test" in sys.argv
               else list(ask_all(answer, load_questions("practice"))))
    print(f"\n{table(results)}")


if __name__ == "__main__":
    main()
