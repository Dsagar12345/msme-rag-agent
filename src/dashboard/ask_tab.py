# src/dashboard/ask_tab.py
"""The Ask a question tab: runs the agent, and shows its answer next to what it looked up."""
import os
import re
import time
from html import escape

import streamlit as st

from src.dashboard.formatting import MONEY_COLUMNS, ordinal, plain, readable
from src.database import db

EXAMPLES = [
    "What's my biggest expense?",
    "Can a bank ask for collateral on a small loan?",
    "Were my sales this year above the limit for GST registration?",
    "Which months ran short of cash?",
    "Bank loan ka faisla kitne din mein hota hai?",
]
MAX_SAVED_ANSWERS = 200


@st.cache_resource(show_spinner=False)
def load_search():
    """The search engine with its vector database and keyword index, built once and shared by every visitor."""
    from src.rag_engine.hybrid_search import HybridSearchEngine
    from src.rag_engine.vector_store import build_vector_store

    return HybridSearchEngine(build_vector_store())


@st.cache_resource
def saved_answers() -> dict:
    """Answers already written, so asking the same thing again doesn't use up the Gemini quota."""
    return {}


# ── Getting an answer ──────────────────────────────────────────────
def ask(business_id: str, question: str) -> dict:
    """Runs the agent. Without a model, the result has what was found and a problem, but no answer."""
    saved = saved_answers()
    key = (business_id, question.lower())
    if key in saved:
        return saved[key]

    with st.status("Loading the document search") as status:
        from src.agent.agent import MSMERAGAgent

        agent = MSMERAGAgent(business_id, load_search())
        result = agent.answer(question, on_step=lambda message: status.update(label=message))

    result["question"] = question
    if not result.get("error"):
        if len(saved) >= MAX_SAVED_ANSWERS:
            saved.clear()
        saved[key] = result
    return result


# ── Showing it ─────────────────────────────────────────────────────
PROBLEMS = {
    "no key": "This copy of the app has no AI model, so it can't write an answer. This is what it found.",
    "bad key": "Google doesn't accept this copy's Gemini key, so the app can't write an answer. This is what it found.",
    "limit": "The free limit on written answers is used up for now, so try again later. This is what it found.",
    "busy": "Several people are asking at once, so there's no written answer. Ask again in a minute. "
            "This is what it found.",
    "error": "The AI didn't respond, so there's no written answer. Ask again in a minute. This is what it found.",
    "unbacked": "The AI's answer had something in it that it didn't find anywhere, so it isn't shown. Ask again in "
                "other words. This is what it found.",
}
CHECKS = {
    True: ("backed", "Backed by its sources",
           "The app compared every amount with the sources, and the AI compared the rest in a second look."),
    False: ("partly", "Not fully backed", "The check found something that the sources don't say. Look at it before you act."),
    None: ("unchecked", "Not checked", "The check against the sources couldn't run this time."),
}


def is_figures(source: dict) -> bool:
    return source["metadata"].get("data_type") == "figures"


def passage_html(passage: dict) -> str:
    """The passage's heading and paragraphs. Single line breaks come from the PDFs and fall mid-sentence."""
    heading, _, text = passage["text"].partition("\n")
    paragraphs = [" ".join(paragraph.split()) for paragraph in text.split("\n\n")]
    places = (passage["meaning_rank"], "by meaning"), (passage["keyword_rank"], "by keywords")
    found = ", ".join(f"{ordinal(place)} {how}" for place, how in places if place)
    return (f'<p class="passage-heading">{escape(heading)}</p>'
            + "".join(f'<p class="passage">{escape(paragraph)}</p>' for paragraph in paragraphs)
            + f'<p class="passage-found">Found {found}</p>')


def amounts_first(table):
    """The sources have little room, so amounts come right after the first column, and empty columns are left out"""
    first, *others = table.dropna(axis="columns", how="all").columns
    return table[[first, *sorted(others, key=lambda column: column not in MONEY_COLUMNS)]]


def show_figures(source: dict):
    """A report as a table, with what was added up below it, and the SQL that it comes from"""
    table, query = source["table"], source["metadata"]["query"]
    lines = source["text"].split("\n")
    if table is not None and not table.empty:
        st.dataframe(readable(amounts_first(table)), hide_index=True, placeholder="",
                     height=min(35 * (len(table) + 1) + 3, 318))
        lines = [line for line in lines if not line.startswith("|")]
    st.html("".join(f'<p class="passage">{escape(line)}</p>' for line in lines))
    if query:
        st.html(f'<p class="passage-found">The SQL behind it, from {escape(query)}.sql</p>')
        st.code(db.load_query(query).strip(), language="sql", wrap_lines=True, height=160)


def cited_in(answer: str) -> set:
    """The numbers in [Source 1], [Source 1, 2] and [Source 1][Source 2]"""
    return {int(number) for group in re.findall(r"\[([^\]]*Source[^\]]*)\]", answer) for number in re.findall(r"\d+", group)}


def show_sources(sources: list, answer: str = None):
    """What was looked up, numbered to match [Source 1] and so on. What the answer doesn't cite comes last."""
    from src.rag_engine.documents import describe_source

    about = [describe_source(source["metadata"]) for source in sources]
    cited = cited_in(answer or "") or set(range(1, len(sources) + 1))
    numbers = sorted(range(1, len(sources) + 1), key=lambda number: (number not in cited, number))

    st.markdown("**Sources**")
    for title, date, note in dict.fromkeys((a["title"], a["date"], a["note"])
                                           for number, a in enumerate(about, start=1) if a["note"] and number in cited):
        st.markdown(f":orange[:material/history: **{title}**, {date}.] {note}")

    for number in numbers:
        if number not in cited and number == next(n for n in numbers if n not in cited):
            st.markdown(":gray[Also looked at]")
        details, source = about[number - 1], sources[number - 1]
        origin = ", ".join(filter(None, (details["publisher"], details["date"])))
        with st.expander(f"**{number}.** {details['title']} :gray[({origin})]", expanded=not answer and number == 1):
            if is_figures(source):
                show_figures(source)
            else:
                st.html(passage_html(source))


def as_markdown(answer: str) -> str:
    """
    "$" would start a formula and "~" a strikethrough in Streamlit's Markdown. "![" would load a picture
    from another site, which no real answer needs.
    """
    return re.sub(r"([$~]|(?<=!)\[)", r"\\\1", answer)


def show_result(result: dict):
    st.subheader(plain(result["question"]), anchor=False)
    if result.get("outside"):
        st.markdown(as_markdown(result["answer"]))
        return
    if result["looked_up"]:
        st.html('<ol class="looked-up">' + "".join(f"<li>{escape(step)}</li>" for step in result["looked_up"]) + "</ol>")

    if result["answer"]:
        answer, sources = st.columns([3, 2], gap="large")
        with answer:
            st.markdown(as_markdown(result["answer"]))
            style, label, explanation = CHECKS[result["grounded"]]
            doubts = "".join(f"<li>{escape(doubt)}</li>" for doubt in result["doubts"])
            st.html(
                f"""<div class="stamp-line"><span class="stamp {style}">{label}</span>
                    <p>{explanation} For information only, not a substitute for a chartered accountant.</p>
                    {f'<ul class="doubts">{doubts}</ul>' if doubts else ''}</div>"""
            )
    else:
        st.info(PROBLEMS[result["problem"]], icon=":material/info:")
        sources = st.container()

    if result["passages"]:
        with sources:
            show_sources(result["passages"], result["answer"])


def show_how_it_works():
    st.html(
        """<ol class="steps">
            <li>The AI decides what your question needs: rules from 178 passages of RBI, CBIC, Income Tax
                Department, MUDRA and MSME Ministry documents, this business's own figures, or both.</li>
            <li>It looks them up, as often as three times. It can only choose from ready-made reports, and
                the database does the sums.</li>
            <li>The app checks every amount in the answer against what was looked up, and the AI checks the
                rest. If something isn't backed, the answer is corrected once. If that doesn't help, it is
                marked, or not shown at all.</li>
        </ol>"""
    )


def use_example():
    st.session_state.question = st.session_state.example
    st.session_state.submitted = st.session_state.example
    st.session_state.example = None


def render(business: dict):
    results = st.session_state.setdefault("results", {})

    with st.form("ask", border=False):
        box, button = st.columns([6, 1], vertical_alignment="bottom")
        box.text_input("Your question, in English, Hindi or Hinglish", key="question", max_chars=300,
                       placeholder="Ask about GST, loans, schemes or this business's own figures")
        if button.form_submit_button("Ask", type="primary", width="stretch"):
            st.session_state.submitted = st.session_state.question
    if local_model := os.getenv("LOCAL_MODEL"):
        st.caption(f"Answers come from {plain(local_model)} on this computer, so nothing is sent anywhere.")
    elif os.getenv("GEMINI_API_KEY"):
        st.caption("Your question and the figures it needs go to Google's Gemini. The figures here are made up, "
                   "so leave out real names and account numbers.")
    st.pills("Or try one of these", EXAMPLES, key="example", on_change=use_example)

    st.space("small")
    question = " ".join((st.session_state.pop("submitted", None) or "").split())
    area = st.empty()
    if len(question) >= 3:
        # Take the last answer off the page. Without the pause, Streamlit sends this together with
        # the progress box and leaves the old answer showing underneath it.
        area.empty()
        time.sleep(0.1)
        with area.container():
            results[business["business_id"]] = ask(business["business_id"], question)

    with area.container():
        if business["business_id"] in results:
            show_result(results[business["business_id"]])
        else:
            st.markdown("**What happens when you ask**")
            show_how_it_works()
