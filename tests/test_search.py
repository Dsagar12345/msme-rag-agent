# tests/test_search.py
"""Tests for the search and the agent. No Gemini key or model download is needed."""
import json
import os

import chromadb
import numpy as np
import pytest

from src.rag_engine import gemini, rag_agent
from src.rag_engine.hybrid_search import HybridSearchEngine, keywords, merge_by_rank
from src.rag_engine.query_classifier import QueryClassifier
from src.rag_engine.rag_agent import MSMERAGAgent
from src.rag_engine.vector_store import EmbeddingModel, MSMEVectorStore


@pytest.fixture(autouse=True)
def no_key_and_no_waiting(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(gemini, "limiter", gemini.CallLimiter(per_hour=1000, seconds_apart=0, longest_wait=0))


def gst_return(month: int) -> dict:
    return {"business_name": "Sharma Textile Traders", "return_period": f"{month:02d}-2023",
            "taxable_value": 100000 * month, "filed_on_time": True}


class FakeVectorStore:
    """Finds the same passages by meaning whatever the question is."""

    def __init__(self, *chunk_ids):
        self.chunk_ids = chunk_ids

    def semantic_search(self, query, n_results=5):
        return [{"chunk_id": chunk_id} for chunk_id in self.chunk_ids]


# ── Labelling questions ────────────────────────────────────────────
@pytest.mark.parametrize("question, category", [
    ("How do I file my GSTR-3B return?", "tax"),
    ("Is there a cess on tobacco?", "tax"),
    ("How do I access credit?", "regulatory"),  # "access" has "cess" in it
    ("Is it necessary to have Udyam?", "scheme"),  # So does "necessary"
    ("What premium do I pay?", "general"),  # "premium" has "emi" in it
    ("Can I get a MUDRA loan?", "general"),  # A tie
    ("What were my sales last month?", "financial"),
    ("Pichle mahine meri sale kitni thi?", "financial"),
    ("पिछले महीने मेरी बिक्री कितनी थी?", "financial"),
])
def test_questions_are_labelled_by_their_keywords(question, category):
    assert QueryClassifier().classify(question) == category


# ── Keyword search ─────────────────────────────────────────────────
def test_keywords_leave_out_filler_and_word_endings():
    assert keywords("How many loans can I get for my businesses?") == keywords("loan business")
    assert keywords("How do I do that?") == []
    assert keywords("What is Section 44AD?") == ["section", "44ad"]
    assert keywords("ITR-4 or GSTR-3B?") == ["itr", "4", "gstr", "3b"]


def test_filler_words_do_not_find_anything():
    """"How many" used to bring up a table of GST registrations, because so few passages have those words."""
    assert HybridSearchEngine(FakeVectorStore()).keyword_search("How many are there?") == []


def test_merging_favours_passages_that_both_searches_found():
    assert merge_by_rank(["a", "b", "c"], ["d", "b"]) == ["b", "a", "d", "c"]
    assert merge_by_rank(["a", "b"], []) == ["a", "b"]


# ── Both searches together ─────────────────────────────────────────
def test_every_document_is_searched():
    """"Interest rate" and "loan" used to limit this question to RBI documents, so it never got to MUDRA's."""
    engine = HybridSearchEngine(FakeVectorStore())
    found = engine.hybrid_search("What interest rate will I pay on a MUDRA loan?")
    assert "mudra_scheme_guide.pdf" in {result["metadata"]["source_file"] for result in found}


def test_results_say_how_they_were_found():
    engine = HybridSearchEngine(FakeVectorStore("rbi_msme_resolution_1", "mudra_scheme_guide_8"))
    found = {result["text"].split("\n")[0]: result for result in engine.hybrid_search("MUDRA processing charges")}
    fees = found["8. Upfront fee/Processing charges."]
    assert (fees["meaning_rank"], fees["keyword_rank"]) == (2, 1)
    assert next(iter(found)) == "8. Upfront fee/Processing charges."  # In both lists, so it comes first
    circular = next(result for heading, result in found.items() if heading.startswith("Resolution Framework"))
    assert (circular["meaning_rank"], circular["keyword_rank"]) == (1, None)


def test_a_question_in_hindi_is_answered_by_meaning_alone():
    engine = HybridSearchEngine(FakeVectorStore("mudra_scheme_guide_7"))
    assert [result["keyword_rank"] for result in engine.hybrid_search("मुद्रा लोन पर ब्याज कितना लगता है?")] == [None]


def test_passages_from_an_older_database_are_ignored():
    engine = HybridSearchEngine(FakeVectorStore("a_passage_that_is_gone", "mudra_scheme_guide_7"))
    assert len(engine.hybrid_search("ब्याज")) == 1


# ── Embeddings ─────────────────────────────────────────────────────
@pytest.fixture
def fake_model(monkeypatch):
    """Vectors that only depend on the length of the text. Returns a list of the texts it was asked for."""
    worked_out = []

    def work_out(self, texts):
        worked_out.extend(texts)
        return np.array([np.full(384, len(text)) + np.arange(384) for text in texts], dtype=np.float32)

    monkeypatch.setattr(EmbeddingModel, "_work_out", work_out)
    return worked_out


def test_saved_vectors_are_reused(tmp_path, fake_model):
    saved_file = str(tmp_path / "embeddings.npz")
    first = EmbeddingModel(saved_file=saved_file)
    vectors = first.embed_passages(["GST", "MUDRA loan"])
    first.save()
    second = EmbeddingModel(saved_file=saved_file)
    assert second.embed_passages(["GST", "MUDRA loan"]) == vectors
    assert fake_model == ["passage: GST", "passage: MUDRA loan"]

    second.embed_passages(["GST", "An edited document"])
    assert fake_model == ["passage: GST", "passage: MUDRA loan", "passage: An edited document"]


def test_the_saved_file_is_only_written_when_the_passages_change(tmp_path, fake_model):
    saved_file = tmp_path / "embeddings.npz"

    def build(*texts):
        """Is the file written again?"""
        if saved_file.exists():
            os.utime(saved_file, (0, 0))
        model = EmbeddingModel(saved_file=str(saved_file))
        model.embed_passages(list(texts))
        model.save()
        return saved_file.stat().st_mtime != 0

    assert build("GST", "MUDRA loan")
    assert not build("GST", "MUDRA loan")
    assert build("GST", "MUDRA loan", "A new document")
    assert build("GST", "MUDRA loan")  # The new document is removed again
    with np.load(saved_file) as saved:
        assert len(saved["keys"]) == 2


def test_questions_and_passages_are_marked_for_the_model(tmp_path, fake_model):
    EmbeddingModel(saved_file=str(tmp_path / "none.npz")).embed_question("What is GST?")
    assert fake_model == ["query: What is GST?"]


def test_token_numbers_are_the_ones_the_model_knows(tmp_path):
    model = EmbeddingModel(saved_file=str(tmp_path / "none.npz"))
    model._tokenizer = type("Tokenizer", (), {"encode": lambda self, text: [0, 9] if text == "?" else [9] * 600})()
    assert model._tokens("?") == [0, 3, 10, 2]  # Start, unknown, one higher than 9, end
    assert len(model._tokens("a long text")) == 512


@pytest.fixture
def store(tmp_path, fake_model):
    return MSMEVectorStore(persist_dir=str(tmp_path / "chromadb"))


def save_passages(path, *numbers):
    path.write_text(json.dumps([
        {"chunk_id": f"guide_{number}", "text": f"Passage {number}", "metadata": {"source_file": "guide.pdf"}}
        for number in numbers
    ]))
    return str(path)


def test_passages_that_are_gone_are_removed(store, tmp_path):
    store.ingest_knowledge_base(save_passages(tmp_path / "chunks.json", 1, 2, 3))
    store.ingest_knowledge_base(save_passages(tmp_path / "chunks.json", 1, 3))
    assert {passage["chunk_id"] for passage in store.semantic_search("Anything")} == {"guide_1", "guide_3"}


def test_vectors_from_the_old_model_are_not_used(tmp_path, fake_model):
    """The old model's vectors are just as long, so nothing would fail. The results would just be wrong."""
    client = chromadb.PersistentClient(path=str(tmp_path / "chromadb"))
    client.create_collection("tax_docs", embedding_function=None).add(
        ids=["old"], documents=["Old"], embeddings=[[1.0] * 384])
    assert MSMEVectorStore(persist_dir=str(tmp_path / "chromadb")).semantic_search("GST") == []


def test_keyword_search_carries_on_without_the_model(store, tmp_path, monkeypatch, capsys):
    store.ingest_knowledge_base(save_passages(tmp_path / "chunks.json", 1))

    def no_internet(self, text):
        raise OSError("could not download the model")

    monkeypatch.setattr(EmbeddingModel, "embed_question", no_internet)
    found = HybridSearchEngine(store).hybrid_search("MUDRA loan")
    assert len(found) == 5
    assert "Could not search by meaning" in capsys.readouterr().out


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
    return MSMERAGAgent("BIZ001", vector_store=FakeVectorStore())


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


def test_gemini_is_asked_twice(agent):
    """Once for the answer and once to check it. It used to be asked to sort some questions as well."""
    agent.client = FakeGemini()
    agent.answer("Tell me about Shishu")
    assert len(agent.client.prompts) == 2
    assert "Answer in the language and script of the question" in agent.client.prompts[0]


def test_search_works_without_a_key(agent):
    assert agent.client is None
    category, passages = agent.search("How can I apply for a MUDRA loan?")
    assert category == "general"
    assert len(passages) == 5

    result = agent.answer("How can I apply for a MUDRA loan?")
    assert result["error"]
    assert result["problem"] == "no key"
