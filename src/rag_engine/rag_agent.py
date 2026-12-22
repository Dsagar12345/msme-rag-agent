# src/rag_engine/rag_agent.py
import os
import re
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.database.db import get_business, get_gst_returns
from src.rag_engine.documents import describe_source, gst_return_passage
from src.rag_engine.gemini import GeminiUnavailable, ask_gemini, get_gemini_client
from src.rag_engine.vector_store import MSMEVectorStore
from src.rag_engine.hybrid_search import HybridSearchEngine
from src.rag_engine.query_classifier import QueryClassifier
from datetime import datetime


class MSMERAGAgent:
    def __init__(self, business_id: str = "BIZ001", vector_store: MSMEVectorStore = None,
                 search_engine: HybridSearchEngine = None, classifier: QueryClassifier = None):
        # Pass vector_store, search_engine and classifier to share them between agents.
        # The API does this so the embedding model and BM25 index load only once.
        print("Initializing MSME RAG Agent...")
        self.business_id = business_id
        self.client = get_gemini_client()

        self.vector_store = vector_store if vector_store is not None else MSMEVectorStore()
        self.search_engine = (search_engine if search_engine is not None
                              else HybridSearchEngine(self.vector_store))
        self.classifier = classifier if classifier is not None else QueryClassifier()

        self.business_profile = self._load_business_profile()
        self.gst_data = self._load_gst_data()

        print(f"✅ RAG Agent ready for: {self.business_profile.get('name', business_id)}")

    def _load_business_profile(self) -> dict:
        try:
            profile = get_business(self.business_id)
            if profile:
                return profile
        except Exception as e:
            print(f"Warning: Could not load business profile: {e}")
        return {"business_id": self.business_id, "name": "Unknown Business"}

    def _load_gst_data(self) -> list:
        try:
            return get_gst_returns(self.business_id, last=6)
        except Exception as e:
            print(f"Warning: Could not load GST data: {e}")
        return []

    def _build_business_context(self) -> str:
        if not self.gst_data:
            return "No financial data available."

        total_revenue = sum(r.get("taxable_value", 0) for r in self.gst_data)
        total_gst = sum(r.get("net_gst_payable", 0) for r in self.gst_data)
        total_itc = sum(r.get("itc_utilized", 0) for r in self.gst_data)
        late_filings = sum(1 for r in self.gst_data if not r.get("filed_on_time", True))

        context = f"""
BUSINESS PROFILE:
- Name: {self.business_profile.get('name', 'N/A')}
- Industry: {self.business_profile.get('industry', 'N/A')}
- GSTIN: {self.business_profile.get('gstin', 'N/A')}
- State: {self.business_profile.get('state', 'N/A')}
- Business Size: {self.business_profile.get('business_size', 'N/A')}

LAST 6 MONTHS FINANCIAL SUMMARY:
- Total Revenue: Rs {total_revenue:,.0f}
- Total GST Paid: Rs {total_gst:,.0f}
- Total ITC Utilized: Rs {total_itc:,.0f}
- Late Filings: {late_filings} out of {len(self.gst_data)} months
- Average Monthly Revenue: Rs {total_revenue/len(self.gst_data):,.0f}

RECENT GST RETURNS:"""

        for record in self.gst_data[-3:]:
            context += f"\n- {record.get('return_period', '')}: Revenue Rs {record.get('taxable_value', 0):,.0f}, GST Rs {record.get('net_gst_payable', 0):,.0f}, Filed on time: {record.get('filed_on_time', True)}"

        return context.strip()

    def _describe_passages(self, chunks: list) -> str:
        """The passages as text for a prompt, each with its number, title and date."""
        knowledge = ""
        for i, chunk in enumerate(chunks):
            source = describe_source(chunk["metadata"])
            details = " | ".join(filter(None, (source["title"], source["publisher"], source["date"], source["note"])))
            knowledge += f"\n[Source {i+1}: {details}]\n{chunk['text']}\n"
        return knowledge

    def _build_prompt(self, query: str, knowledge: str, business_context: str) -> str:
        return f"""You are an expert financial advisor for Indian MSME businesses.
You have deep knowledge of GST, Income Tax, RBI regulations, and government schemes.
Always give practical, actionable advice specific to the business situation.

BUSINESS CONTEXT:
{business_context}

RELEVANT KNOWLEDGE BASE:
{knowledge}

QUESTION: {query}

INSTRUCTIONS:
1. Take every fact, figure and rule from the business context or the knowledge base above. If they don't answer the question, say so instead of guessing
2. Answer specifically for THIS business using their actual numbers where relevant
3. Cite your sources using [Source X] notation
4. Give concrete actionable steps not generic advice
5. Keep answer clear and under 300 words
6. If a source's date or note shows that its rules may have changed, say so in the answer
7. If the question isn't about tax, loans, government schemes or running a business, say that you can only help with those, and stop there
8. End with ONE specific action they should take today

ANSWER:"""

    def _check_hallucination(self, answer: str, knowledge: str, business_context: str) -> bool | None:
        """True if the sources back the answer, False if not, None if the check couldn't run."""
        prompt = f"""Check whether an answer is backed by its sources.

SOURCES:
{business_context}

{knowledge}

ANSWER:
{answer}

Every fact, figure, date and rule in the answer has to come from the sources. Ignore general
advice, such as talking to an accountant.
Reply with one word: YES if the sources back all of it, NO if they don't.

Grounded (YES/NO):"""

        try:
            reply = ask_gemini(self.client, prompt)
        except GeminiUnavailable as e:
            print(f"Warning: Could not check the answer: {e}")
            return None
        verdict = re.match(r"\W*(YES|NO)\b", reply.upper())
        return verdict[1] == "YES" if verdict else None

    def search(self, query: str) -> tuple[str, list]:
        """Sorts the question into a category and finds the best passages. Works without a Gemini key."""
        # Step 1: Classify
        classification = self.classifier.classify(query)
        category = classification["category"]
        print(f"📋 Category: {category} ({classification['confidence']} confidence)")

        # Step 2: Hybrid search
        chunks = self.search_engine.hybrid_search(
            query=query,
            category=category if category != "general" else None,
            n_results=5,
            business_id=self.business_id
        )
        if category == "financial":
            # The business's own figures come straight from the database, newest first, so that
            # "last month" means the last month. The two best documents follow them.
            latest = [gst_return_passage(self.business_id, r) for r in reversed(self.gst_data[-3:])]
            chunks = latest + [c for c in chunks if c["metadata"].get("data_type") != "gst_return"][:2]

        print(f"🔍 Retrieved {len(chunks)} relevant chunks")
        return category, chunks

    def answer(self, query: str, on_step=None) -> dict:
        """
        Answers a question. on_step, if given, is called with a short message as each step
        starts, so the dashboard can show progress.
        """
        on_step = on_step or (lambda message: None)
        print(f"\n{'='*55}")
        print(f"Processing: {query!r}")
        print('='*55)

        # Steps 1 and 2: Classify and search
        on_step("Searching the documents")
        category, chunks = self.search(query)

        # Step 3: Business context
        business_context = self._build_business_context()

        # Step 4: Build prompt
        knowledge = self._describe_passages(chunks)
        prompt = self._build_prompt(query, knowledge, business_context)

        # Step 5: Generate answer
        on_step("Writing the answer with Gemini")
        print("🤖 Generating answer with Gemini...")
        try:
            answer = ask_gemini(self.client, prompt)
        except GeminiUnavailable as e:
            # The details stay in the logs. Whoever asked only needs to know what kind of problem it was.
            print(f"Warning: No answer from Gemini: {e}")
            return {
                "query": query,
                "answer": "Could not generate an answer.",
                "category": category,
                "sources": [],
                "passages": chunks,
                "chunks_used": len(chunks),
                "grounded": None,
                "error": True,
                "problem": e.problem,
                "timestamp": datetime.now().isoformat()
            }

        # Step 6: Hallucination check
        on_step("Checking the answer against its sources")
        is_grounded = self._check_hallucination(answer, knowledge, business_context)
        if is_grounded is False:
            print("⚠️  The sources don't fully back this answer")

        # Step 7: Return result. The sources are in order of relevance, each listed once.
        sources = list(dict.fromkeys(c["metadata"].get("source_file", "N/A") for c in chunks))

        result = {
            "query": query,
            "answer": answer,
            "category": category,
            "sources": sources,
            "passages": chunks,
            "chunks_used": len(chunks),
            "grounded": is_grounded,
            "timestamp": datetime.now().isoformat()
        }

        print(f"✅ Answer generated ({len(answer)} chars)")
        print(f"📚 Sources: {sources}")
        return result


# ── Test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    agent = MSMERAGAgent(business_id="BIZ001")

    test_questions = [
        "What is my GST compliance status and am I at risk of penalties?",
        "How can I apply for a MUDRA loan and what documents do I need?",
    ]

    for question in test_questions:
        result = agent.answer(question)
        print(f"\n{'='*55}")
        print(f"Q: {question}")
        print(f"{'='*55}")
        print(f"ANSWER:\n{result['answer']}")
        print(f"\nSources: {result['sources']}")
        print(f"Grounded: {result['grounded']}")
        print(f"{'='*55}\n")
