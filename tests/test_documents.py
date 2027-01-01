# tests/test_documents.py
"""Tests for turning documents into passages. No model download is needed."""
import json
from pathlib import Path

import numpy as np
import pytest

from src.data_pipeline import document_processor
from src.data_pipeline.document_processor import (
    build_passages, clean_text, drop_running_lines, import_new_pdfs, pdf_to_markdown, split_into_passages,
)
from src.rag_engine.documents import DOCUMENTS, describe_source, searchable_text
from src.rag_engine.vector_store import EmbeddingModel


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


# ── Splitting ──────────────────────────────────────────────────────
def test_every_section_becomes_a_passage_with_its_heading():
    document = "# Title\n\nAn introduction.\n\n## 8. Fees\nWaived by most banks.\n\n## 9. Security\nNone up to ₹10 lakh.\n"
    assert split_into_passages(document) == ["8. Fees\nWaived by most banks.", "9. Security\nNone up to ₹10 lakh."]


def test_long_sections_are_cut_between_paragraphs_and_repeat_the_heading():
    paragraphs = [f"({i}) " + "The buyer has to pay. " * 9 for i in range(1, 5)]
    passages = split_into_passages("## Q.14. Late payment?\n" + "\n\n".join(paragraphs), longest=500)
    assert len(passages) == 2
    assert passages[0].startswith("Q.14. Late payment?\n(1) The buyer")
    assert passages[1].startswith("Q.14. Late payment? (continued)\n(3) The buyer")
    assert all(passage.endswith("has to pay.") for passage in passages)


def test_long_paragraphs_are_cut_after_a_sentence():
    text = "Form No. 10-IEA is filed under section 139(1) of the Act by the taxpayer. " * 12
    for passage in split_into_passages("## Form\n" + text, longest=300):
        assert passage.endswith("by the taxpayer.")  # And not after "No."


def test_a_short_leftover_stays_with_the_part_before_it():
    text = "\n\n".join(["The first paragraph. " * 12, "The second paragraph. " * 12, "The end."])
    passages = split_into_passages("## Heading\n" + text, longest=300)
    assert len(passages) == 2
    assert passages[1].endswith("The second paragraph.\n\nThe end.")


def test_splitting_copes_with_a_very_long_word():
    """This used to run forever."""
    passages = split_into_passages("## Link\nSee https://example.com/" + "x" * 1200 + " for the rules.", longest=500)
    assert passages[0].startswith("Link\nSee")
    assert passages[-1].endswith("for the rules.")
    assert "".join(passages).count("x") == 1200 + "https://example.com/".count("x")


# ── From PDF to Markdown ───────────────────────────────────────────
class FakePDF:
    def __init__(self, pages):
        self.pages = [type("Page", (), {"extract_text": lambda self, text=text: text})() for text in pages]

    def __enter__(self):
        return self

    def __exit__(self, *error):
        pass


@pytest.fixture
def fake_pdf(monkeypatch):
    import pdfplumber
    monkeypatch.setattr(pdfplumber, "open", lambda path: FakePDF(PAGES))


# The same heading is on every page, like "Figure 1" and "Figure 2", but not at its edge
PAGES = [f"Ministry of MSME\nText {letter} one.\nText {letter} two.\n{number}. Section number {number}\n"
         f"Text {letter} three.\nText {letter} four.\nPage {number} of 4"
         for number, letter in enumerate("abcd", start=1)]


def test_headers_and_footers_are_dropped():
    text = "\n".join(drop_running_lines(PAGES))
    assert "Ministry of MSME" not in text and "of 4" not in text
    assert all(f"{number}. Section number {number}" in text for number in range(1, 5))
    assert text.count("Text ") == 16


def test_headings_are_marked(fake_pdf):
    markdown = pdf_to_markdown("guide.pdf", "Guide")
    assert markdown.startswith("# Guide\n\nText a one.")
    assert "\n## 2. Section number 2\nText b three." in markdown


def test_new_pdfs_are_imported_once_and_only_if_listed(fake_pdf, monkeypatch, tmp_path, capsys):
    pdfs, documents = tmp_path / "pdfs", tmp_path / "documents"
    pdfs.mkdir(), documents.mkdir()
    for name in ("new", "checked", "unlisted"):
        (pdfs / f"{name}.pdf").touch()
    (documents / "checked.md").write_text("# Checked by hand")
    monkeypatch.setattr(document_processor, "DOCUMENTS",
                        {"new.pdf": {"title": "New guide"}, "checked.pdf": {"title": "Checked"}})

    import_new_pdfs(pdfs, documents)
    assert (documents / "new.md").read_text().startswith("# New guide")
    assert (documents / "checked.md").read_text() == "# Checked by hand"
    assert not (documents / "unlisted.md").exists()
    assert "Skipped unlisted.pdf" in capsys.readouterr().out


# ── The files in the repo ──────────────────────────────────────────
@pytest.fixture(scope="module")
def passages():
    return json.loads(Path("data/processed/knowledge_base_chunks.json").read_text(encoding="utf-8"))


def test_the_passages_match_the_documents(passages):
    """If this fails, a document or the splitting was changed. Run document_processor.py and vector_store.py."""
    assert passages == build_passages()


def test_the_saved_vectors_match_the_passages(passages):
    """If this fails, run vector_store.py. Without saved vectors, the first start takes much longer."""
    with np.load("data/processed/embeddings.npz") as saved:
        assert set(saved["keys"].tolist()) == {EmbeddingModel._key(searchable_text(passage)) for passage in passages}


def test_every_document_is_used_and_listed(passages):
    assert {passage["metadata"]["source_file"] for passage in passages} == set(DOCUMENTS)
    assert {f"{path.stem}.pdf" for path in Path("data/documents").glob("*.md")} == set(DOCUMENTS)


def test_no_website_menus_are_left_in_the_passages(passages):
    assert not [p["chunk_id"] for p in passages if "foportal" in p["text"] or "Register (http" in p["text"]]


def test_the_title_is_searched_too(passages):
    passage = next(p for p in passages if "7. Interest rate" in p["text"])
    assert searchable_text(passage).startswith("MUDRA loan scheme: salient features. 7. Interest rate")


def test_describe_source_for_the_businesss_own_figures():
    about = describe_source({"data_type": "figures", "title": "Sales by month", "period": "December 2023"})
    assert about == {"title": "Sales by month", "publisher": "this business", "date": "December 2023", "note": ""}
