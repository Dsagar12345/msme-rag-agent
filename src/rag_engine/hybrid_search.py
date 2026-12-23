# src/rag_engine/hybrid_search.py
import json
import os
import re
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import snowballstemmer
from rank_bm25 import BM25Okapi

from src.rag_engine.documents import searchable_text
from src.rag_engine.vector_store import MSMEVectorStore

CANDIDATES = 25  # How many passages each of the two searches puts forward

# Words that say nothing about the subject. The documents rarely ask questions, so to a keyword
# search "how many" looks like a rare and important term, and it would find tables of numbers.
FILLER_WORDS = frozenset("""
    a about after all also an and any are as at be been before being but by can could did do does each few for
    from get had has have he her here his how i if in into is it its just many may me more most much must my no
    nor not now of off on once only or other our out over own per same shall she should so some such than that
    the their them then there these they this those through to too under until up upon was we were what when
    where which while who whom why will with would you your
""".split())


def keywords(text: str) -> list:
    """The words worth matching, cut back to their stems so that "loans" also finds "loan"."""
    words = re.sub(r"[^a-z0-9]+", " ", text.lower()).split()
    words = [word for word in words if word not in FILLER_WORDS and (len(word) > 1 or word.isdigit())]
    return snowballstemmer.stemmer("english").stemWords(words)  # A stemmer can't be shared between threads


def merge_by_rank(*rankings: list, k: int = 60) -> list:
    """
    Reciprocal rank fusion: each ID gets 1 / (60 + its place) from every list it is in.

    Places can be added up where scores can't: a keyword score of 12 and a meaning score of 0.8 are
    on different scales. 60 is the usual value. It stops one first place from beating two good ones.
    """
    scores = {}
    for ranking in rankings:
        for place, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0) + 1 / (k + place)
    return sorted(scores, key=scores.get, reverse=True)


class HybridSearchEngine:
    """
    Searches every document in two ways, and merges the results.

    Keywords (BM25) are best for exact terms such as "Section 44AD". Meaning (embeddings) is best for
    questions in other words than the document's, or in another language.
    """

    def __init__(self, vector_store: MSMEVectorStore,
                 chunks_file: str = "data/processed/knowledge_base_chunks.json"):
        self.vector_store = vector_store
        with open(chunks_file, "r", encoding="utf-8") as f:
            self.passages = {passage["chunk_id"]: passage for passage in json.load(f)}
        self.bm25 = BM25Okapi([keywords(searchable_text(passage)) for passage in self.passages.values()])
        print(f"✅ Keyword index built for {len(self.passages)} passages")

    def keyword_search(self, query: str, n_results: int = 5) -> list:
        """The IDs of the passages that share the most telling words with the question, best first."""
        scores = dict(zip(self.passages, self.bm25.get_scores(keywords(query))))
        return [chunk_id for chunk_id in sorted(scores, key=scores.get, reverse=True)[:n_results]
                if scores[chunk_id] > 0]

    def hybrid_search(self, query: str, n_results: int = 5) -> list:
        """The best passages from both searches, each with its place in either (None if it wasn't found)."""
        by_meaning = [found["chunk_id"] for found in self.vector_store.semantic_search(query, CANDIDATES)
                      if found["chunk_id"] in self.passages]  # The database may be older than the file
        by_keyword = self.keyword_search(query, CANDIDATES)

        def place(chunk_id, ranking):
            return ranking.index(chunk_id) + 1 if chunk_id in ranking else None

        return [
            {
                "text": self.passages[chunk_id]["text"],
                "metadata": self.passages[chunk_id]["metadata"],
                "meaning_rank": place(chunk_id, by_meaning),
                "keyword_rank": place(chunk_id, by_keyword),
            }
            for chunk_id in merge_by_rank(by_meaning, by_keyword)[:n_results]
        ]


# ── Test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    engine = HybridSearchEngine(MSMEVectorStore())
    for question in ("What is GST input tax credit and how to claim it?",
                     "MUDRA loan eligibility and application process",
                     "What is Section 44AD presumptive taxation?",
                     "Kya kirana dukaan MSME mein aati hai?"):
        print(f"\n🔍 {question}")
        for result in engine.hybrid_search(question, n_results=2):
            print(f"   {result['metadata']['source_file']} "
                  f"(by meaning: {result['meaning_rank']}, by keywords: {result['keyword_rank']})")
            print(f"   {' '.join(result['text'].split())[:180]}...")
