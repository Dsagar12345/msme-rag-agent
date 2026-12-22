# MSME RAG Agent

[![Tests](https://github.com/Dsagar12345/msme-rag-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/Dsagar12345/msme-rag-agent/actions/workflows/tests.yml)

Answers tax, loan and government-scheme questions for small Indian businesses. Each answer uses public documents and the business's own GST figures, and cites its sources.

It has a dashboard, a REST API, and a SQL database of sample GST returns and bank entries.

![The dashboard's Financial health tab: a score out of 100 with its five parts, alerts, and charts of sales and GST](docs/dashboard.png)

## How a question is answered

1. `query_classifier.py` sorts the question into tax, regulatory, scheme, research or financial. It matches keywords first and asks Gemini only if none match. On a tie, the agent searches every category.
2. `hybrid_search.py` searches that category in two ways: BM25 for exact terms such as "Section 44AD", and embeddings for meaning. It merges the scores (40% and 60%) and keeps the best five passages. For questions about the business's own figures, such as "What was my revenue last month?", its three latest GST returns come first, straight from the SQL database.
3. `rag_agent.py` puts those passages and a summary of the business's last six GST returns into one prompt, and asks Gemini for an answer with sources. Each passage carries its document's date, so the answer can say when a rule may have changed.
4. A second Gemini call compares the whole answer with the passages and GST figures it was given, and sets a `grounded` flag on the result: true, false, or null if the check couldn't run.

Every Gemini call goes through `gemini.py`, which keeps calls at least five seconds apart, stops at 60 an hour, and gives up on a call after 30 seconds.

| Question | Category | Best source found |
|---|---|---|
| How do I file my GSTR-3B return? | tax | `gst_concept_guide.pdf` |
| How to register under the Udyam portal? | scheme | `udyam_registration_guide.pdf` |
| What relief is there if I cannot repay my loan? | regulatory | `rbi_msme_resolution.pdf` |

## What is in the repo

| Folder | What it does |
|---|---|
| `streamlit_app.py`, `src/dashboard` | The Streamlit dashboard |
| `src/database` | The SQL: table definitions, one file per query, and the Python that runs them |
| `src/data_pipeline` | Splits PDFs into chunks, and generates sample GST and bank data |
| `src/rag_engine` | The classifier, ChromaDB vector store, hybrid search and agent |
| `src/financial_intelligence` | A health score and alerts worked out from GST returns, without an LLM |
| `src/api` | A FastAPI app that serves the agent, health score and alerts over HTTP |
| `tests` | Tests for all of the above, and a setup check |
| `data/processed` | 441 chunks from seven documents by RBI, CBIC, the Income Tax Department, MUDRA, SIDBI and the Ministry of MSME, with their saved embeddings |

## Run it

You need Python 3.11 or newer.

```
git clone https://github.com/Dsagar12345/msme-rag-agent.git
cd msme-rag-agent
pip install -r requirements.txt
```

For written answers, get a Gemini API key from [Google AI Studio](https://aistudio.google.com) and put it in a file called `.env` in the project folder:

```
GEMINI_API_KEY=your_key_here
```

Then start the dashboard:

```
streamlit run streamlit_app.py
```

The first start creates the sample data and the search database, which takes a few seconds. Without a key, everything except the written answers still works, and the Ask tab shows the passages it found.

Two more settings can go in `.env`:

| Setting | What it does | Default |
|---|---|---|
| `GEMINI_MODEL` | The Gemini model that writes the answers | `gemini-3.5-flash-lite` |
| `GEMINI_CALLS_PER_HOUR` | The most Gemini calls the app makes in an hour, for all visitors together. An answer takes two or three. | `60` |

### From the command line

```
python src/data_pipeline/generate_synthetic_data.py
python src/rag_engine/vector_store.py
python src/rag_engine/rag_agent.py
```

The first creates the SQL database, the second builds the ChromaDB database, and the third answers two sample questions. The health score and alerts need only the first:

```
python src/financial_intelligence/health_scorer.py
python src/financial_intelligence/alert_system.py
```

If you already have a `data/chromadb` folder from before 16 December 2026, delete it. Older databases used a different distance measure, which makes the scores wrong.

## The SQL database

The sample data is in a SQLite file, `data/msme.db`, with three tables:

| Table | Rows | One row for each |
|---|---|---|
| `businesses` | 3 | Business |
| `gst_returns` | 72 | Monthly GST return, two years for each business |
| `bank_transactions` | 543 | Bank entry, one year for each business |

- [`schema.sql`](src/database/schema.sql) rejects impossible figures, such as using more input tax credit than the tax due or filing two returns for one month.
- Days late and total tax are worked out in a view, so they can't disagree with the returns they come from.
- [`queries/`](src/database/queries) has one file per question. They use window functions, a self-join, a common table expression and conditional sums.
- The dashboard and API open the database read-only.

## The embedding model

Search uses `all-MiniLM-L6-v2`. By default it runs the copy that comes with ChromaDB, which needs no PyTorch. If you install `sentence-transformers`, it runs through PyTorch and can use a GPU. The two give the same vectors, but the first needs about 375 MB of memory instead of 650 MB.

Vectors for the documents are saved in `data/processed/embeddings.npz` and looked up by their text. After changing the documents, run `vector_store.py` to update them.

## Run the API

`src/api/main.py` serves the agent over HTTP with FastAPI. Build the two databases first (the first two commands under [From the command line](#from-the-command-line)), then start the API from the project folder:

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

The first question loads the embedding model, so it takes longer. After that, an answer takes several seconds, because of the gap between Gemini calls. All businesses share one embedding model and one BM25 index.

If the key is missing, the database is empty or the Gemini limit is used up, `/ask` returns a 503 error that says what to do. If Gemini doesn't answer, it returns a 502 error. The details of a Gemini error go to the server's logs and not to the caller.

The API has no login. The command above makes it reachable only from your own computer. Add a login before you open it to anyone else.

## Put the dashboard online

Streamlit Community Cloud hosts it free from this repo.

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Select **Create app**, then **Yup, I have an app**.
3. Choose this repository, the `main` branch, and `streamlit_app.py` as the main file.
4. Under **Advanced settings**, choose Python 3.12 and paste this into **Secrets**, with your own key:

   ```
   GEMINI_API_KEY = "your_key_here"
   ```

5. Select **Deploy**.

Anyone with the link can ask questions, and they all use your key. Use one from a Google project without billing, so that they can't cost you money. The app also stops at 60 Gemini calls an hour, and after that it shows the passages it found instead of an answer. Repeated questions are answered from memory and don't count.

If the app breaks, visitors see a short message. The details are in the app's logs, under **Manage app**.

The app sleeps after 12 hours without a visitor, and the next visitor has to wake it.

## Tests

```
pip install -r requirements-dev.txt
python -m pytest
```

They need no Gemini key. The SQL queries are checked against the same sums done in pandas. GitHub runs the tests on every pull request and every change to `main`.

## Limits

- The GST and bank figures are synthetic, with 18% GST on everything.
- Some source documents are out of date. The GST guide is from January 2018, the loan relief in one RBI document closed to new requests in September 2021, and two documents give the old ₹10 lakh limit for loans without collateral. The dashboard shows each document's date and what has changed since, and the agent passes both to Gemini. Those notes are written by hand in `documents.py`, so they need updating when a rule changes.
- The documents and the embedding model are in English. Questions written in Hindi script find the wrong passages.
- The Udyam document is a 2020 statistics bulletin, not a registration guide, so answers about registering are thin.
- The grounding check is another Gemini call, so it can be wrong too.
- Answers are for information and don't replace a chartered accountant.
