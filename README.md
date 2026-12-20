# MSME RAG Agent

Answers tax, loan and government-scheme questions for small Indian businesses. Each answer uses public documents and the business's own GST figures, and cites its sources.

## How a question is answered

1. `query_classifier.py` sorts the question into tax, regulatory, scheme, research or financial. It matches keywords first and asks Gemini only if none match. On a tie, the agent searches every category.
2. `hybrid_search.py` searches that category in two ways: BM25 for exact terms such as "Section 44AD", and embeddings for meaning. It merges the scores (40% and 60%) and keeps the best five passages.
3. `rag_agent.py` puts those passages and a summary of the business's last six GST returns into one prompt, and asks Gemini for an answer with sources.
4. A second Gemini call checks the answer against the passages and sets a `grounded` flag on the result.

| Question | Category | Best source found |
|---|---|---|
| How do I file my GSTR-3B return? | tax | `gst_concept_guide.pdf` |
| How to register under the Udyam portal? | scheme | `udyam_registration_guide.pdf` |
| What relief is there if I cannot repay my loan? | regulatory | `rbi_msme_resolution.pdf` |

## What is in the repo

| Folder | What it does |
|---|---|
| `src/data_pipeline` | Splits PDFs into chunks, and generates sample GST and bank data |
| `src/rag_engine` | The classifier, ChromaDB vector store, hybrid search and agent |
| `src/financial_intelligence` | A health score and alerts worked out from GST returns, without an LLM |
| `src/api` | A FastAPI app that serves the agent, health score and alerts over HTTP |
| `tests` | Tests for the API, and a setup check |
| `data/processed` | 441 chunks from seven documents by RBI, CBIC, the Income Tax Department, MUDRA, SIDBI and the Ministry of MSME, plus three sample businesses |

## Run it

You need Python 3.11 or newer and a Gemini API key from [Google AI Studio](https://aistudio.google.com).

```
git clone https://github.com/Dsagar12345/msme-rag-agent.git
cd msme-rag-agent
pip install chromadb sentence-transformers rank_bm25 google-genai pandas python-dotenv pdfplumber fastapi uvicorn
```

Create a file called `.env` in the project folder:

```
GEMINI_API_KEY=your_key_here
```

Then run these from the project folder:

```
python src/data_pipeline/generate_synthetic_data.py
python src/rag_engine/vector_store.py
python src/rag_engine/rag_agent.py
```

The first creates the sample GST and bank data, the second builds the ChromaDB database, and the third answers two sample questions.

The health score and alerts need only the sample data, not the API key:

```
python src/financial_intelligence/health_scorer.py
python src/financial_intelligence/alert_system.py
```

The agent uses `gemini-3.5-flash-lite`. To use another model, set `GEMINI_MODEL` in `.env`.

If you already have a `data/chromadb` folder from before 16 December 2026, delete it and run `vector_store.py` again. Older databases used a different distance measure, which makes the scores wrong.

## Run the API

`src/api/main.py` serves the agent over HTTP with FastAPI. Build the sample data and the database first (the first two commands above), then start the API from the project folder:

```
uvicorn src.api.main:app --reload
```

Open http://127.0.0.1:8000/docs to try every endpoint in the browser.

| Method | Path | What it returns | Needs the Gemini key |
|---|---|---|---|
| GET | `/health` | `{"status": "ok"}` | No |
| GET | `/businesses` | The three sample businesses | No |
| GET | `/businesses/{business_id}/health-score` | The health score out of 100, with its five parts | No |
| GET | `/businesses/{business_id}/alerts` | Alerts from the GST returns, most urgent first | No |
| POST | `/ask` | An answer, its sources and the `grounded` flag | Yes |

For example:

```
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How can I apply for a MUDRA loan?", "business_id": "BIZ001"}'
```

The first question loads the embedding model, so it takes longer. After that, each answer takes 10–20 seconds, because the agent waits between Gemini calls to stay inside the free-tier rate limit. All businesses share one embedding model and one BM25 index. If the key is missing or the database is empty, `/ask` returns a 503 error that says what to do.

The API tests need no key and no database:

```
pip install pytest httpx
python -m pytest tests/test_api.py
```

## Limits

- The GST and bank figures are synthetic.
- The grounding check reads only the start of the top three passages, so it can miss smaller errors.
- There is a REST API but no web interface yet.
- Answers are for information and don't replace a chartered accountant.
