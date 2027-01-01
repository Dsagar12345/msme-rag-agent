# tests/test_search.py
"""Tests for the search. No model download is needed."""
import json
import os

import chromadb
import numpy as np
import pytest

from src.rag_engine.hybrid_search import HybridSearchEngine, keywords, merge_by_rank
from src.rag_engine.vector_store import EmbeddingModel, MSMEVectorStore


class FakeVectorStore:
    """Finds the same passages by meaning whatever the question is."""

    def __init__(self, *chunk_ids):
        self.chunk_ids = chunk_ids

    def semantic_search(self, query, n_results=5):
        return [{"chunk_id": chunk_id} for chunk_id in self.chunk_ids]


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
