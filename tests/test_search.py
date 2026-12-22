# tests/test_search.py
"""Tests for document cleanup, search and the agent. No Gemini key or model download is needed."""
import numpy as np
import pytest

from src.data_pipeline.document_processor import chunk_financial_document, clean_text
from src.rag_engine import gemini, rag_agent
from src.rag_engine.documents import DOCUMENTS, describe_source, gst_return_passage
from src.rag_engine.hybrid_search import HybridSearchEngine
from src.rag_engine.query_classifier import QueryClassifier
from src.rag_engine.rag_agent import MSMERAGAgent
from src.rag_engine.vector_store import EmbeddingModel


@pytest.fixture(autouse=True)
def no_key_and_no_waiting(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(gemini, "limiter", gemini.CallLimiter(per_hour=1000, seconds_apart=0, longest_wait=0))


def gst_return(month: int) -> dict:
    return {"business_name": "Sharma Textile Traders", "return_period": f"{month:02d}-2023",
            "taxable_value": 100000 * month, "filed_on_time": True}


class FakeVectorStore:
    """Returns fixed semantic search results."""

    def __init__(self, results=()):
        self.results = list(results)

    def semantic_search(self, **kwargs):
        return self.results


# ── Repairing PDF text ─────────────────────────────────────────────
@pytest.mark.parametrize("damaged, repaired", [
    ("rreeggiissttrraattiioonn.", "registration."),
    ("MMMiiinnniiissstttrrryyy ooofff MMMSSSMMMEEE", "Ministry of MSME"),
    ("ttoottaall 11,,0011,,0033,,115522 eemmppllooyymmeenntt", "total 1,01,03,152 employment"),
    ("RRss.. 22 CCrr.. ttoo 55 CCrr..", "Rs. 2 Cr. to 5 Cr."),
    ("(https://uuddyyaammrreeggiissttrraattiioonn..ggoovv..iinn)", "(https://udyamregistration.gov.in)"),
    ("up to `20 lakh", "up to ₹20 lakh"),
])
def test_damaged_text_is_repaired(damaged, repaired):
    assert clean_text(damaged) == repaired


@pytest.mark.parametrize("text", [
    "The assessee's committee will address 22 success stories",
    "Section 80JJAA, clause (xxiii) and (iii)",
    "1,11,188 firms, 55% in 2022",
    "https://www.incometax.gov.in/iec/foportal/",
])
def test_normal_text_is_left_alone(text):
    assert clean_text(text) == text


def test_splitting_copes_with_a_very_long_word():
    """This used to run forever."""
    chunks = chunk_financial_document("See https://example.com/" + "x" * 1200 + " for the rules.", "test")
    assert chunks[0]["text"].startswith("See https://example.com/")
    assert chunks[-1]["text"].endswith("for the rules.")
    assert all(len(chunk["text"]) <= 500 for chunk in chunks)


# ── Sorting questions ──────────────────────────────────────────────
@pytest.mark.parametrize("question, category", [
    ("How do I file my GSTR-3B return?", "tax"),
    ("Is there a cess on tobacco?", "tax"),
    ("How do I access credit?", "regulatory"),  # "access" has "cess" in it
    ("Is it necessary to have Udyam?", "scheme"),  # So does "necessary"
    ("What premium do I pay?", "general"),  # "premium" has "emi" in it
    ("Can I get a MUDRA loan?", "general"),  # A tie, so every category is searched
])
def test_keywords_match_only_at_the_start_of_a_word(question, category):
    assert QueryClassifier().classify(question)["category"] == category


@pytest.mark.parametrize("reply, category", [
    ("CATEGORY: scheme\nCONFIDENCE: high", "scheme"),
    ("CATEGORY: scheme or tax\nCONFIDENCE: low", "general"),
    (RuntimeError("503"), "general"),
])
def test_gemini_sorts_questions_without_a_keyword(reply, category):
    classifier = QueryClassifier()
    classifier.client = FakeGemini(answer=reply)
    assert classifier.classify("What help is there for a small shop?")["category"] == category


# ── Search ─────────────────────────────────────────────────────────
def test_every_matching_gst_return_is_kept():
    """All of a business's returns start with the same words. They used to be merged into one."""
    results = [{**gst_return_passage("BIZ001", gst_return(month)), "score": 0.9} for month in range(1, 6)]
    engine = HybridSearchEngine(FakeVectorStore(results))
    found = engine.hybrid_search("GST filing record", category="financial", business_id="BIZ001")
    assert {r["metadata"]["period"] for r in found} == {f"{month:02d}-2023" for month in range(1, 6)}


def test_saved_embeddings_are_reused(tmp_path, monkeypatch):
    worked_out = []

    def fake_model(self, texts):
        worked_out.extend(texts)
        return np.array([[len(text), 1.0] for text in texts], dtype=np.float32)

    monkeypatch.setattr(EmbeddingModel, "_work_out", fake_model)
    saved_file = tmp_path / "embeddings.npz"

    first = EmbeddingModel(saved_file=str(saved_file))
    vectors = first.embed(["GST", "MUDRA loan"])
    first.save()
    second = EmbeddingModel(saved_file=str(saved_file))
    assert second.embed(["GST", "MUDRA loan"]) == vectors
    assert worked_out == ["GST", "MUDRA loan"]

    second.embed(["GST", "An edited document"])
    assert worked_out == ["GST", "MUDRA loan", "An edited document"]


def test_every_document_has_a_date():
    engine = HybridSearchEngine(FakeVectorStore())
    files = {chunk["metadata"]["source_file"] for chunk in engine.chunk_registry["all"]}
    assert files == set(DOCUMENTS)


def test_describe_source_for_a_gst_return():
    source = describe_source(gst_return_passage("BIZ001", gst_return(12))["metadata"])
    assert source["title"] == "GST return for December 2023"


# ── Agent ──────────────────────────────────────────────────────────
class FakeGemini:
    """Gives one reply to the main prompt and another to the check against the sources."""

    def __init__(self, check="YES", answer="Visit your bank [Source 1]."):
        self.check = check
        self.answer = answer
        self.prompts = []
        self.models = self

    def generate_content(self, model, contents):
        self.prompts.append(contents)
        reply = self.check if "Grounded (YES/NO)" in contents else self.answer
        if isinstance(reply, Exception):
            raise reply
        return type("Response", (), {"text": reply})()


@pytest.fixture
def agent():
    store = FakeVectorStore()
    return MSMERAGAgent("BIZ001", vector_store=store, search_engine=HybridSearchEngine(store),
                        classifier=QueryClassifier())


@pytest.fixture(autouse=True)
def sample_returns(monkeypatch):
    """The agent reads the business and its returns from the database. These stand in for it."""
    monkeypatch.setattr(rag_agent, "get_business", lambda business_id: {"name": "Sharma Textile Traders"})
    monkeypatch.setattr(rag_agent, "get_gst_returns",
                        lambda business_id, last=None: [gst_return(month) for month in range(7, 13)])


@pytest.mark.parametrize("check, grounded", [
    ("YES", True),
    ("**Yes.**", True),
    ("NO", False),
    ("No. A YES would need a source for the 9% rate.", False),
    ("The sources cover most of it", None),
    (RuntimeError("429 quota exceeded"), None),  # A check that didn't run is not a pass
])
def test_grounded_reports_what_the_check_found(agent, check, grounded):
    agent.client = FakeGemini(check)
    steps = []
    result = agent.answer("How can I apply for a MUDRA loan?", on_step=steps.append)
    assert result["answer"] == "Visit your bank [Source 1]."
    assert result["grounded"] is grounded
    assert len(result["passages"]) == 5
    assert len(steps) == 3


def test_the_check_reads_the_whole_answer_and_every_source(agent):
    """It used to read only the start of the answer and of three passages."""
    agent.client = FakeGemini(answer="Visit your bank. " * 60 + "The rate is 9%.")
    result = agent.answer("How can I apply for a MUDRA loan?")
    check = agent.client.prompts[1]
    assert "The rate is 9%." in check
    assert all(passage["text"] in check for passage in result["passages"])
    assert "Average Monthly Revenue" in check


def test_sources_are_listed_once_in_order_of_relevance(agent):
    agent.client = FakeGemini()
    result = agent.answer("How can I apply for a MUDRA loan?")
    files = [passage["metadata"]["source_file"] for passage in result["passages"]]
    assert result["sources"] == sorted(set(files), key=files.index)


@pytest.mark.parametrize("question, note", [
    ("How do I file my GSTR-3B return?", "GST: concept and status | CBIC | January 2018 | GST rates"),
    ("Can a bank ask for collateral on a small loan?", "rose to ₹20 lakh on 1 April 2026"),
])
def test_gemini_is_told_what_has_changed_since_a_source(agent, question, note):
    agent.client = FakeGemini()
    agent.answer(question)
    assert note in agent.client.prompts[0]


def test_details_of_a_failure_go_to_the_logs_only(agent, capsys):
    agent.client = FakeGemini(answer=RuntimeError("secret detail"))
    result = agent.answer("How can I apply for a MUDRA loan?")
    assert result["problem"] == "error"
    assert len(result["passages"]) == 5
    assert "secret detail" not in str(result)
    assert "secret detail" in capsys.readouterr().out


def test_own_figures_come_from_the_database_newest_first(agent):
    category, passages = agent.search("What was my revenue last month?")
    assert category == "financial"
    assert [p["metadata"].get("period") for p in passages[:3]] == ["12-2023", "11-2023", "10-2023"]


def test_search_works_without_a_key(agent):
    assert agent.client is None
    category, passages = agent.search("Tell me something useful")  # No keyword matches
    assert category == "general"
    assert len(passages) == 5

    result = agent.answer("How can I apply for a MUDRA loan?")
    assert result["error"]
    assert result["problem"] == "no key"
