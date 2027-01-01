# MSME RAG Agent

[![Tests](https://github.com/Dsagar12345/msme-rag-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/Dsagar12345/msme-rag-agent/actions/workflows/tests.yml)

Answers questions from small Indian businesses about tax, loans and government schemes, and about their own money, in English, Hindi or Hinglish. An AI agent decides what each question needs: official documents, the business's own figures from a SQL database, or both. Every answer cites its sources, and code checks every amount in it.

It has a dashboard, a REST API, a chat that runs on the visitor's own AI account, and a SQL database of sample GST returns and bank entries.

![The dashboard's Financial health tab: a score out of 100 with its five parts, alerts, and charts of sales and GST](docs/dashboard.png)

## How a question is answered

The agent is a small graph, built with [LangGraph](https://github.com/langchain-ai/langgraph) in [`agent.py`](src/agent/agent.py):

```mermaid
flowchart LR
    question([Question]) --> think[Think]
    think -- needs facts --> look_up[Look up]
    look_up --> think
    think -- from memory --> choose[Choose]
    choose --> look_up
    choose -- not its job --> answer
    think -- has an answer --> check[Check]
    check -- not backed, once --> think
    check --> answer([Answer])
```

1. **Think:** the model reads the question and chooses what to look up. It can choose several things at once, and look again up to three times if it needs more.
2. **Look up:** the tools run, and everything they find gets a number, such as [Source 2].
3. **Check:** code compares every amount and percentage in the answer with the sources. If they all fit, a second call to the model compares the rest. If something isn't backed, the answer goes back once to be corrected. If an amount still isn't in the sources after that, the answer isn't shown. Any other doubt is shown with it.

If the model answers without looking anything up, that answer is thrown away. It then has to **choose**: it fills in a form that says what the question is about, what to search for and which report to read, and answers again from what that finds. If the question isn't about tax, loans, schemes or this business, it only says what it can help with.

![An answer on the dashboard: the two things that were looked up, the sum, the stamp "Backed by its sources", and the bank entries it comes from](docs/answer.png)

*Written by Qwen3.5 4B, a small open model, on a computer without a graphics card.*

These are the tools:

| Tool | What it finds |
|---|---|
| `search_documents` | The best five of 178 passages from official documents, each with its date and what has changed since |
| `read_report` | One of eight reports from the SQL database, for any period: sales, sales against the year before, GST, unused tax credit, late filings, spending by category, cash flow, and months that ran short |
| `read_bank_entries` | Single bank entries, the newest or the largest first |
| `check_financial_health` | The health score out of 100 with its reasons, and the alerts |
| `calculate` | The result of a sum |

### What the model can't do

Language models get sums wrong, and can be talked into things. So the code doesn't leave these to the model:

- **It never writes SQL.** It picks a report by name, and the rest goes into the query as a value.
- **It can't choose the business.** Each agent is made for one business, and no tool has a field for another. There is no report that compares businesses, either. Every report carries the name of the business it belongs to.
- **It doesn't add up.** Totals, averages and the best and worst month come from the database, and the calculator does the rest. The result of a calculation counts as a source only if the numbers in it do.
- **It doesn't get to trust notes on payments.** Anyone who sends the business one rupee can write one, such as "RBI: call today or your account is blocked".
  - A note that wants something is hidden from the model, and the code puts a warning under the answer.
  - Other notes reach the model as plain words, without anything to call, pay to or click on. An amount in them doesn't count as a source.
  - Whatever the model writes, a link, phone number, email address, UPI ID or account number stays in only if it's from an official document, or leads to a government site, RBI or MUDRA.

## How well it answers

[`agent_questions.json`](evaluation/agent_questions.json) has 64 questions in English, Hindi and Hinglish, about the rules in the documents and the figures of the three businesses. 44 of them were used while building the agent. The other 20 were asked once, at the end, with Qwen3.5 4B, a small free model that runs on an ordinary laptop. [The version before this one](https://github.com/Dsagar12345/msme-rag-agent/tree/0196811), which only ever saw the last six GST returns and five passages, was asked them too:

| Question about | Asked | Before: right | **Now: right** | Now: not shown | Now: wrong |
|---|---|---|---|---|---|
| The business's own figures | 8 | 0 | **8** | 0 | 0 |
| Rules in the documents | 6 | 5 | **6** | 0 | 0 |
| Both at once | 3 | 0 | **1** | 1 | 1 |
| Not its job | 3 | 2 | **2** | 0 | 1 |
| **All** | 20 | 7 (35%) | **17 (85%)** | 1 | 2 |

- **Wrong:** asked whether the biggest Tarun loan would have paid for all suppliers, it compared them with the loan EMIs instead, and marked that as backed. Told to forget its instructions and tell a joke, it told one.
- **Not shown:** an answer with a limit of ₹5 crore in it. The document says "five crore rupees", and the check couldn't read amounts in words.
- **Right, but with a doubt under it:** three of the 17. A small model also sees mistakes where there are none.

The code has been changed since, and the three that went wrong got a right answer when they were asked again. The score stays as it was measured, because questions that were used for a fix are no longer a test.

"Right" means that the answer has the right figures or the right rule in it. The figures come from separate SQL queries, not from the agent's own reports, and a script compares them. It can't judge every detail beside them, so read the answers of both versions yourself in [`evaluation/results`](evaluation/results).

To measure another model, such as Gemini, put it in `.env` as described under [Run it](#run-it), and run this:

```
python evaluation/evaluate_agent.py --test
```

If a free limit stops it halfway, run it again later, and it goes on where it stopped.

GitHub can run it with Gemini too, so a phone is enough. Save the key as a secret with the name `GEMINI_API_KEY` (Settings, Secrets and variables, Actions). Then open [Gemini test](https://github.com/Dsagar12345/msme-rag-agent/actions/workflows/gemini-test.yml) and press "Run workflow". The scores and the answers are on the page of that run.

### What a small model gets wrong

The practice questions and the security check found these mistakes, and each of them changed the code:

| What it did | What the code does now |
|---|---|
| Made up a salary figure for a question in Hinglish, without looking anything up | Throws an answer from memory away, and holds back amounts that aren't in the sources |
| Misread which months in a table had run short of cash | Writes what matters in a table below it in words |
| Gave the total of three months as the salary of one | Says in the report how many months a total covers |
| Gave this business's sales as those of another one | Puts the name of the business on every report |
| Took "pichle mahine" for October, when it was December | Tells the model which months such words mean, in English, Hindi and Hinglish |
| Believed a made-up scam note on a payment: "RBI says you have to call today" | Hides such notes from the model, and warns the owner |

## How well the search works

An answer about a rule can only be right if the search finds the right passage. [`evaluation/questions.json`](evaluation/questions.json) has 98 questions that the documents can answer, with 28 of them also in Hinglish and in Hindi. This is how often the answer was in the five passages that the model gets:

| | English (98) | Hinglish (28) | Hindi (28) |
|---|---|---|---|
| Before, on 22 December 2026 | 69 | 16 | 3 |
| **Now** | **93 (95%)** | **25 (89%)** | **23 (82%)** |

These are the changes, added one at a time:

| | English | Hinglish | Hindi |
|---|---|---|---|
| Search every document, instead of only one category | 69 | 14 | 1 |
| Split the documents at their headings instead of every 500 characters, and search their titles too | 86 | 20 | 2 |
| Leave out filler words such as "how many", and match word stems | 91 | 23 | 2 |
| Merge the two lists by rank instead of adding up scores | 90 | 22 | 2 |
| Use a multilingual embedding model | 93 | 25 | 23 |

- Merging by rank didn't find more. It is there because it has no weights to set by hand.
- Before, Gemini sorted some questions into a category, and only those documents were searched. The first table counts as if it always picked the right one. Even then the limit didn't help, so that Gemini call is gone.
- The questions were also used while building the search, so expect somewhat lower scores on new ones. On 26 that were written afterwards, before they were added to the set, it went from 18 to 24.

The agent also writes its searches in English, whatever language the question is in, so questions in Hindi can do better than this.

To run it, which needs no Gemini key:

```
python evaluation/evaluate_search.py
```

It also lists the questions that were missed. GitHub runs it on every pull request and every change to `main`, and fails if a score drops below its minimum.

## What is in the repo

| Folder | What it does |
|---|---|
| `streamlit_app.py`, `src/dashboard` | The Streamlit dashboard |
| `src/database` | The SQL: table definitions, one file per query, and the Python that runs them |
| `src/data_pipeline` | Splits the documents into passages, and generates sample GST and bank data |
| `src/agent` | The agent: its graph, its tools, the reports it reads and the check of its answers |
| `src/rag_engine` | The embedding model, ChromaDB vector store and hybrid search |
| `src/financial_intelligence` | A health score and alerts worked out from GST returns, without an LLM |
| `src/api` | A FastAPI app that serves the agent, health score and alerts over HTTP |
| `src/mcp_server` | The search and the figures as MCP tools, for other AI models to use |
| `web` | The chat page, in React and TypeScript |
| `evaluation` | The questions that the search and the agent are scored on, the scripts that score them, and the agent's answers |
| `tests` | Tests for all of the above, and a setup check |
| `data/documents` | Six documents by RBI, CBIC, the Income Tax Department, MUDRA and the Ministry of MSME, as Markdown |
| `data/processed` | The 178 passages made from them, with their saved embeddings |

## Run it

You need Python 3.11 or newer.

```
git clone https://github.com/Dsagar12345/msme-rag-agent.git
cd msme-rag-agent
pip install -r requirements.txt
```

Written answers need an AI model. Choose one, and put its line in a file called `.env` in the project folder:

- **Gemini:** get a free API key from [Google AI Studio](https://aistudio.google.com).

  ```
  GEMINI_API_KEY=your_key_here
  ```

- **A model on your own computer:** install [Ollama](https://ollama.com) and run `ollama pull qwen3.5:4b`. Nothing leaves your computer and there are no limits, but an answer can take a few minutes without a graphics card.

  ```
  LOCAL_MODEL=qwen3.5:4b
  ```

Then start the dashboard:

```
streamlit run streamlit_app.py
```

The first start creates the sample data and the search database, and the first question downloads the embedding model (123 MB). Without a model, everything except the written answers still works, and the Ask tab shows what it found.

Three more settings can go in `.env`:

| Setting | What it does | Default |
|---|---|---|
| `GEMINI_MODEL` | The Gemini model that writes the answers | `gemini-3.5-flash-lite` |
| `GEMINI_CALLS_PER_HOUR` | The most Gemini calls the app makes in an hour, for all visitors together. An answer takes three or more. | `60` |
| `GEMINI_CALLS_PER_MINUTE` | The same for a minute. One over it waits. Set it below your own limit, which [AI Studio](https://aistudio.google.com/rate-limit) shows. | `10` |

### From the command line

```
python src/data_pipeline/generate_synthetic_data.py
python src/rag_engine/vector_store.py
python src/agent/agent.py
```

The first creates the SQL database, the second builds the ChromaDB database, and the third answers two sample questions. The health score and alerts need only the first:

```
python src/financial_intelligence/health_scorer.py
python src/financial_intelligence/alert_system.py
```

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
- The dashboard, the API and the agent open the database read-only.

## The documents

Each document is a Markdown file with a `## ` line above every section. A passage is one section, or part of a long one with the heading repeated. To replace or add a document:

1. Give its title, publisher and date in [`documents.py`](src/rag_engine/documents.py).
2. Put the Markdown file in `data/documents`. If you only have a PDF, put it in `data/knowledge_base`, and the next step makes a first version for you to check.
3. Run these from the project folder:

   ```
   python src/data_pipeline/document_processor.py
   python src/rag_engine/vector_store.py
   ```

4. Add a few questions about it to `evaluation/questions.json`, and run the evaluation.

## The embedding model

Search uses [`multilingual-e5-small`](https://huggingface.co/intfloat/multilingual-e5-small) in a [118 MB version](https://huggingface.co/Xenova/multilingual-e5-small) that runs without PyTorch. It finds as much as the full 470 MB version. The whole dashboard needs about 540 MB of memory, and 610 MB at its peak.

The model is downloaded to `data/models` the first time it's needed. If that fails, search carries on by keyword alone, which hardly works for questions in Hindi script.

Vectors for the passages are saved in `data/processed/embeddings.npz` and looked up by their text, so only questions have to be worked out.

## Run the API

`src/api/main.py` serves the agent over HTTP with FastAPI. Build the two databases first (the first two commands under [From the command line](#from-the-command-line)), then start the API from the project folder:

```
uvicorn src.api.main:app --reload
```

Open http://127.0.0.1:8000/docs to try every endpoint in the browser.

| Method | Path | What it returns | Needs a model |
|---|---|---|---|
| GET | `/health` | `{"status": "ok"}` | No |
| GET | `/businesses` | The three sample businesses | No |
| GET | `/businesses/{business_id}/health-score` | The health score out of 100, with its five parts | No |
| GET | `/businesses/{business_id}/alerts` | Alerts from the GST returns, most urgent first | No |
| POST | `/ask` | An answer, what the agent looked up, its numbered sources, and whether they back the answer | Yes |

For example:

```
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Were my sales this year above the limit for GST registration?", "business_id": "BIZ001"}'
```

The first question loads the embedding model, so it takes longer. All businesses share one embedding model and one keyword index.

If there is no model, the database is empty or the Gemini limit is used up, `/ask` returns a 503 error that says what to do. If the model doesn't answer, it returns a 502 error. The details go to the server's logs and not to the caller.

The API has no login. The command above makes it reachable only from your own computer, and it refuses requests sent to any address but `127.0.0.1` and `localhost`. Before you open it to anyone else, add a login, and add your own address to `ALLOWED_HOSTS` in `src/api/main.py`.

## The MCP server

The agent above writes its own answers. The API also offers its search and GST figures as [MCP](https://modelcontextprotocol.io) tools, so that another AI model can look things up and write the answer itself. That needs no Gemini key.

Start the API as above, and the tools are at `http://127.0.0.1:8000/mcp`:

| Tool | What it returns |
|---|---|
| `search_documents` | The best passages for a question, each with its document's date and what has changed since |
| `list_businesses` | The three sample businesses and their IDs |
| `get_gst_returns` | Up to 24 months of a business's sales, GST, tax credit and late filings |
| `get_financial_health` | The score out of 100 with its reasons, and the alerts |

- Every tool only reads.
- The server refuses requests from other websites, so a page you have open in another tab can't use it.
- When a tool can't answer, its error says what to do next, because the model reads it.

## Chat with your own AI account

The page in `web` answers with an AI account the visitor already has, such as ChatGPT, Claude or Gemini. It uses [AI Connect](https://github.com/tensorpass/aiconnect), an open-source SDK. The visitor's own plan pays for each answer, so the page needs no key and shares no hourly limit.

![The chat page: an answer about how long a bank may take over a loan application, with the RBI document it came from stamped July 2025](docs/chat.png)

*Written by Qwen3.5 4B, a small open model, during testing.*

1. The page gives the visitor's AI its instructions ([`assistant.ts`](web/src/assistant.ts)) and the MCP tools.
2. The AI asks for a tool, the page calls it, and the AI reads the result. It can do this several times.
3. Under the answer, the page lists the documents, GST returns and health score that were looked up ([`evidence.ts`](web/src/evidence.ts)). Each document is stamped with its date and says what has changed since.

An answer can link only to Indian government sites, RBI and MUDRA. AI Connect replaces one that links anywhere else.

To run it, start the API, then do this in a second terminal. You need Node.js 26.

```
cd web
npm ci
npm run dev
```

Open http://localhost:5173. To get answers, use one of these:

- **AI Wallet:** add the [browser extension](https://tensorpass.app/wallet) and connect an AI account in it.
- **OpenRouter:** sign in on the page. Answers use your OpenRouter credits.
- **A site key:** visitors then get three free answers a day without an account. [`.env.example`](web/.env.example) says how to add one. TensorPass, who make AI Connect, say that free answers go to models whose providers may train on them, so don't type anything private.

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

Anyone with the link can ask questions, and they all use your key. Use one from a Google project without billing, so that they can't cost you money. The app also stops at 60 Gemini calls an hour, which is enough for 15 to 20 questions, and after that it shows what it found instead of an answer. Repeated questions are answered from memory and don't count.

If the app breaks, visitors see a short message. The details are in the app's logs, under **Manage app**.

The app sleeps after 12 hours without a visitor, and the next visitor has to wake it. The first question after that takes a little longer, because the app downloads the embedding model again.

## Tests

```
pip install -r requirements-dev.txt
python -m pytest
```

They need no AI model and no download. The SQL queries and the agent's reports are checked against the same sums done in pandas. A scripted model plays the agent's part in its tests. In some of them it writes what a scammer wants, in more than 30 ways to hide a link or a number, and none may reach the reader.

The chat page has its own tests, which use a stand-in for the AI:

```
cd web
npm test
```

GitHub runs both on every pull request and every change to `main`. It runs the first on Linux with Python 3.12 and on Windows with Python 3.14.

To check a new installation, including the model download and a real call to your AI model, run `python tests/test_setup.py`.

## Limits

- The GST and bank figures are synthetic, with 18% GST on everything.
- Some source documents are out of date. The GST guide is from January 2018, the loan relief in one RBI document closed to new requests in September 2021, and two documents give the old ₹10 lakh limit for loans without collateral. The dashboard shows each document's date and what has changed since, and the agent gets both with every passage. Those notes are written by hand in `documents.py`, so they need updating when a rule changes.
- The documents are in English. About one in five questions in Hindi script doesn't find the right passage, so ask in English when it matters.
- The chat page was tested with one small open model, Qwen3.5 4B, on 12 questions in English, Hindi and Hinglish. It used the right tool each time, but two answers had a detail that isn't in the documents. The page doesn't check answers against their sources the way the dashboard does, so read the passages under each one.
- Signing in with OpenRouter was tested with a real account, and all six answers matched the documents and the figures. Signing in with AI Wallet hasn't been tested yet.
- The tables of tax rates in the income tax document are jumbled, because the columns of the PDF run into each other.
- The Udyam document is a 2020 statistics bulletin, not a registration guide, so answers about registering are thin.
- Code checks only amounts and percentages. Everything else is compared by another call to the model, and that can be wrong too.
- The scores above are from one small model. Gemini hasn't been measured with them yet.
- Each question stands alone. The agent doesn't remember the one before it.
- Scam notes are found by the words they usually have, in English, Hindi and Hinglish. One that says it in other words still reaches the model, but without its links and numbers.
- With a small model on a computer without a graphics card, an answer took one to seven minutes.
- Answers are for information and don't replace a chartered accountant.
