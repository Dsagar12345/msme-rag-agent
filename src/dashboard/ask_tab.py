# src/dashboard/ask_tab.py
"""The Ask a question tab: runs the RAG agent and shows its answer next to the sources."""
import os
import re
import time
from html import escape

import streamlit as st

from src.dashboard.formatting import ordinal, plain, with_rupee_signs

EXAMPLES = [
    "How do I apply for a MUDRA loan?",
    "What is presumptive taxation under Section 44AD?",
    "Can a bank ask for collateral on a small loan?",
    "What was my revenue last month?",
    "Bank loan ka faisla kitne din mein hota hai?",
]
MAX_SAVED_ANSWERS = 200


@st.cache_resource(show_spinner=False)
def load_search() -> dict:
    """The vector database and keyword index, built once and shared by every visitor."""
    from src.rag_engine.hybrid_search import HybridSearchEngine
    from src.rag_engine.vector_store import build_vector_store

    vector_store = build_vector_store()
    return {"vector_store": vector_store, "search_engine": HybridSearchEngine(vector_store)}


@st.cache_resource
def saved_answers() -> dict:
    """Answers already written, so asking the same thing again doesn't use up the Gemini quota."""
    return {}


# ── Getting an answer ──────────────────────────────────────────────
def ask(business_id: str, question: str) -> dict:
    """Runs the agent. If Gemini can't be used, the result has the passages and a problem, but no answer."""
    saved = saved_answers()
    key = (business_id, question.lower())
    if key in saved:
        return saved[key]

    with st.status("Loading the document search") as status:
        from src.rag_engine.rag_agent import MSMERAGAgent

        agent = MSMERAGAgent(business_id, **load_search())
        result = agent.answer(question, on_step=lambda message: status.update(label=message))

    result["question"] = question
    if result.get("error"):
        result["answer"] = None
    else:
        if len(saved) >= MAX_SAVED_ANSWERS:
            saved.clear()
        saved[key] = result
    return result


# ── Showing it ─────────────────────────────────────────────────────
PROBLEMS = {
    "no key": "This copy of the app has no Gemini key, so it can't write an answer. "
              "These are the passages the answer would be based on.",
    "limit": "The free limit on written answers is used up for now, so try again later. "
             "These are the passages the answer would be based on.",
    "busy": "Several people are asking at once, so there's no written answer. Ask again in a minute. "
            "These are the passages it would be based on.",
    "error": "Gemini didn't respond, so there's no written answer. Ask again in a minute. "
             "These are the passages it would be based on.",
}
CHECKS = {
    True: ("backed", "Backed by its sources",
           "A second Gemini call compared this answer with the sources and GST figures it used."),
    False: ("partly", "Not fully backed",
            "A second Gemini call found something here that the sources don't say. Check it before you act."),
    None: ("unchecked", "Not checked",
           "The check against the sources couldn't run this time."),
}


def is_gst_return(passage: dict) -> bool:
    return passage["metadata"].get("data_type") == "gst_return"


def passage_html(passage: dict) -> str:
    """The passage's heading and paragraphs. Single line breaks come from the PDFs and fall mid-sentence."""
    if is_gst_return(passage):
        return f'<p class="passage">{escape(with_rupee_signs(passage["text"]))}</p>'
    heading, _, text = passage["text"].partition("\n")
    paragraphs = [" ".join(paragraph.split()) for paragraph in text.split("\n\n")]
    return (f'<p class="passage-heading">{escape(heading)}</p>'
            + "".join(f'<p class="passage">{escape(paragraph)}</p>' for paragraph in paragraphs))


def how_it_was_found(passage: dict) -> str:
    """For example "1st by meaning, 3rd by keywords"."""
    if is_gst_return(passage):
        return "Taken straight from the database"
    places = (passage["meaning_rank"], "by meaning"), (passage["keyword_rank"], "by keywords")
    return "Found " + ", ".join(f"{ordinal(place)} {how}" for place, how in places if place)


def show_sources(passages: list, open_first: bool):
    """The passages, numbered to match [Source 1] and so on in the answer."""
    from src.rag_engine.documents import describe_source

    sources = [describe_source(passage["metadata"]) for passage in passages]
    st.markdown("**Sources**")
    for title, date, note in dict.fromkeys((s["title"], s["date"], s["note"]) for s in sources if s["note"]):
        st.markdown(f":orange[:material/history: **{title}**, {date}.] {note}")

    for number, (source, passage) in enumerate(zip(sources, passages), start=1):
        origin = ", ".join(filter(None, (source["publisher"], source["date"])))
        label = f"**{number}.** {source['title']} :gray[({origin})]"
        with st.expander(label, expanded=open_first and number == 1):
            st.html(f'{passage_html(passage)}<p class="passage-found">{how_it_was_found(passage)}</p>')


def show_result(result: dict):
    st.subheader(plain(result["question"]), anchor=False)
    if result["category"] == "financial":
        st.caption("Took this business's latest GST returns from the database, then searched every document.")

    if result["answer"]:
        answer, sources = st.columns([3, 2], gap="large")
        with answer:
            # "$" would start a formula and "~" a strikethrough in Streamlit's Markdown. "![" would
            # load a picture from another site, which no real answer needs.
            st.markdown(re.sub(r"([$~]|(?<=!)\[)", r"\\\1", result["answer"]))
            style, label, explanation = CHECKS[result["grounded"]]
            st.html(
                f"""<div class="stamp-line"><span class="stamp {style}">{label}</span>
                    <p>{explanation} For information only, not a substitute for a chartered accountant.</p></div>"""
            )
    else:
        st.info(PROBLEMS[result["problem"]], icon=":material/info:")
        sources = st.container()

    with sources:
        show_sources(result["passages"], open_first=not result["answer"])


def show_how_it_works():
    st.html(
        """<ol class="steps">
            <li>Searches 178 passages from RBI, CBIC, Income Tax Department, MUDRA and MSME Ministry
                documents, by meaning and by keyword.</li>
            <li>Asks Gemini to write an answer from the best five passages and the business's last
                six GST returns.</li>
            <li>Checks the answer against those passages and tells you whether they back it up.</li>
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
                       placeholder="Ask about GST, income tax, loans or schemes")
        if button.form_submit_button("Ask", type="primary", width="stretch"):
            st.session_state.submitted = st.session_state.question
    if os.getenv("GEMINI_API_KEY"):
        st.caption("Questions go to Google's Gemini, so leave out names, account numbers and other private details.")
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
