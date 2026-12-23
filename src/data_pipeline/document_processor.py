# src/data_pipeline/document_processor.py
"""Splits the source documents into passages for the search.

The documents are Markdown files in data/documents, with a "## " line above each section. To add
one, first give it a title, publisher and date in src/rag_engine/documents.py. Then put the file
there, or put its PDF in data/knowledge_base to have a first version made from it. After that, run
this from the project folder, followed by vector_store.py:

    python src/data_pipeline/document_processor.py
    python src/rag_engine/vector_store.py
"""
import json
import os
import re
import sys
from collections import Counter
from itertools import groupby
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.rag_engine.documents import DOCUMENTS

# ── Text Cleanup ───────────────────────────────────────────────────
ROMAN_NUMERAL = re.compile(r"\W*x{0,3}(ix|iv|v?i{0,3})\W*", re.IGNORECASE)

def runs(word: str) -> list:
    """Splits a word into repeated characters: "oobb" becomes [("o", 2), ("b", 2)]"""
    return [(character, len(list(group))) for character, group in groupby(word)]

def times_printed(word: str) -> int:
    """
    Some PDFs fake bold type by printing each letter two or three times, so "registration"
    comes out as "rreeggiissttrraattiioonn". Returns how many times each character of a word
    was printed: 2 or 3 for words like that, 1 for normal text.
    """
    if word in ("aa", "aaa"):
        return len(word)
    if ROMAN_NUMERAL.fullmatch(word):  # List numbers such as (xxiii)
        return 1

    lengths = [length for _, length in runs(word)]
    if any(character.isdigit() for character in word):
        # Real numbers don't repeat their commas and points, but "11,,0011,,0033" does
        marks = [length for character, length in runs(word) if not character.isalnum()]
        copies = min(marks, default=1)
        return copies if copies in (2, 3) and all(length % copies == 0 for length in lengths) else 1

    letters = [length for character, length in runs(word) if character.isalpha()]
    repeated = [length for length in letters if length >= 2]
    # One letter may be missing its copies, because a word can be cut at the edge of a chunk
    if len(repeated) < 2 or len(letters) - len(repeated) > 1:
        return 1
    return 3 if Counter(repeated).most_common(1)[0][0] % 3 == 0 else 2

def undouble(word: str, copies: int) -> str:
    return "".join(character * max(1, round(length / copies)) for character, length in runs(word))

def clean_text(text: str) -> str:
    """Repairs two problems left by PDF extraction: repeated letters, and rupee signs read as backticks"""
    # A link can start normally and only then repeat its letters
    text = re.sub(r"(\(?https?://)(\S+)", lambda m: m[1] + undouble(m[2], times_printed(m[2])), text)

    parts = re.split(r"(\s+)", text)  # Words at even positions, the spaces between them at odd ones
    words = parts[::2]
    copies = [times_printed(word) for word in words]
    for i in range(1, len(words) - 1):
        # "22" could be a real 22 or a repeated 2. If both neighbours are repeated, so is the number.
        around = copies[i - 1]
        if words[i].isdigit() and around > 1 and around == copies[i + 1]:
            if all(length % around == 0 for _, length in runs(words[i])):
                copies[i] = around
    parts[::2] = [undouble(word, n) if n > 1 else word for word, n in zip(words, copies)]

    return re.sub(r"\ufffd?`\s?(?=\d)", "₹", "".join(parts))

# ── From PDF to Markdown ───────────────────────────────────────────
HEADING = re.compile(r"^(?:Q\.? ?\d+\.|\d{1,2}\.) +[A-Z].*|^[A-Z][A-Z ,&()–-]{5,}:?$", re.MULTILINE)

def drop_running_lines(pages: list, edge: int = 3) -> list:
    """
    Takes out headers and footers: lines among the first or last three of a page that are there on at
    least half of the pages, whatever their page number is
    """
    def pattern(line):
        return re.sub(r"\d+", "#", line.strip())

    def at_edge(position, lines):
        return position < edge or position >= len(lines) - edge

    pages = [page.split("\n") for page in pages]
    on_pages = Counter(line for lines in pages for line in {
        pattern(line) for position, line in enumerate(lines) if at_edge(position, lines)})
    running = {line for line, count in on_pages.items() if count >= max(3, len(pages) / 2)}
    return ["\n".join(line for position, line in enumerate(lines)
                      if not (at_edge(position, lines) and pattern(line) in running)) for lines in pages]

def pdf_to_markdown(pdf_path: str, title: str) -> str:
    """The text of a PDF, with "## " in front of the lines that look like headings"""
    import pdfplumber

    with pdfplumber.open(pdf_path) as pdf:
        pages = [page.extract_text() or "" for page in pdf.pages]
    text = clean_text("\n".join(drop_running_lines(pages)))
    return f"# {title}\n\n" + HEADING.sub(lambda line: f"\n## {line[0]}", text).strip() + "\n"

def import_new_pdfs(pdf_folder: str = "data/knowledge_base", documents_folder: str = "data/documents"):
    """Makes a Markdown file from each PDF that doesn't have one yet. Existing files are left alone."""
    for pdf in sorted(Path(pdf_folder).glob("*.pdf")):
        document = Path(documents_folder) / f"{pdf.stem}.md"
        if document.exists():
            continue
        if pdf.name not in DOCUMENTS:
            print(f"⚠️  Skipped {pdf.name}: add its title, publisher and date to src/rag_engine/documents.py first")
            continue
        document.write_text(pdf_to_markdown(pdf, DOCUMENTS[pdf.name]["title"]), encoding="utf-8")
        print(f"📄 Made {document}. Check its headings, the lines that start with ##, and run this again")

# ── Splitting ──────────────────────────────────────────────────────
LONGEST = 900  # Characters in a passage. The embedding model can read about twice as many.
SENTENCE_END = re.compile(r"(?<=\w{4}[.;?])\s+|(?<=\)[.;])\s+")

def cut_long_paragraph(text: str, room: int):
    """Cuts after a sentence if there is one, or else at the end of a line or word"""
    while len(text) > room:
        sentence_ends = [match.start() for match in SENTENCE_END.finditer(text, 0, room)]
        cut = max(sentence_ends, default=0) or max(text.rfind("\n", 0, room), text.rfind(" ", 0, room))
        if cut <= 0:  # One very long word
            cut = room
        yield text[:cut].strip()
        text = text[cut:].strip()
    yield text

def split_into_passages(document: str, longest: int = LONGEST) -> list:
    """
    Splits a document at its headings, so that each passage is about one thing.

    A section that is too long is cut between paragraphs, or between sentences if a single paragraph
    is too long. Every part starts with the section's heading, so that it makes sense by itself.
    """
    passages = []
    for section in re.split(r"^## ", document, flags=re.MULTILINE)[1:]:  # [0] is the title
        heading, _, body = section.partition("\n")
        room = longest - len(heading)

        parts = [""]
        for paragraph in re.split(r"\n\s*\n", body.strip()):
            for piece in cut_long_paragraph(paragraph.strip(), room):
                if parts[-1] and len(parts[-1]) + len(piece) > room:
                    parts.append("")
                parts[-1] = f"{parts[-1]}\n\n{piece}".strip()
        if len(parts) > 1 and len(parts[-1]) < room / 4:  # Too little to stand by itself
            parts[-2:] = [f"{parts[-2]}\n\n{parts[-1]}"]

        passages += [f"{heading.strip()}{' (continued)' if i else ''}\n{part}" for i, part in enumerate(parts)]
    return passages

# ── Main Processor ─────────────────────────────────────────────────
def build_passages(documents_folder: str = "data/documents") -> list:
    """Every passage of every document, with an ID and the name of its source"""
    passages = []
    for file_name in sorted(DOCUMENTS):
        name = Path(file_name).stem
        document = (Path(documents_folder) / f"{name}.md").read_text(encoding="utf-8")
        for number, text in enumerate(split_into_passages(document), start=1):
            passages.append({"chunk_id": f"{name}_{number}", "text": text, "metadata": {"source_file": file_name}})
    return passages

def process_all_documents(output_file: str = "data/processed/knowledge_base_chunks.json") -> list:
    """Imports any new PDFs, then splits every document and saves the passages for the search"""
    import_new_pdfs()
    passages = build_passages()
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(passages, f, indent=2, ensure_ascii=False)

    per_document = Counter(passage["metadata"]["source_file"] for passage in passages)
    for file_name, count in sorted(per_document.items()):
        print(f"   {file_name:33} {count:3} passages")
    print(f"✅ {len(passages)} passages from {len(per_document)} documents, saved to {output_file}")
    return passages

if __name__ == "__main__":
    process_all_documents()
