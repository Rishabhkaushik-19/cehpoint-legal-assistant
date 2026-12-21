# Cehpoint Legal Research Assistant

A self-hosted research assistant for Indian IT and data protection law. Ask a question in plain English and get an answer made of **verbatim quotes from the statute**, each tagged with its exact section and one click away from the full text.

Every quote is checked by code against the stored law before it is shown, so the citations you see are real.

## What it covers

| Document | Sections |
| --- | --- |
| Information Technology Act, 2000 | 125 |
| Digital Personal Data Protection Act, 2023 | 44 |
| IT (Intermediary Guidelines and Digital Media Ethics Code) Rules, 2021 | 23 |
| CERT-In Cyber Security Directions, 2022 | 9 |

## Features

- **Cited answers.** Each point is one claim, one section and one exact quote.
- **Honest refusals.** Questions the loaded law does not answer get a clear "not found" with the closest matching sections.
- **Library.** Browse Act, then Chapter, then Section; search instantly by keyword; read the exact statute text.
- **Upload your own Act.** Add a PDF or HTML bare Act and it becomes searchable straight away.
- **Research threads.** Create one thread per client matter, save question-and-answer pairs, pin sections with notes, and print the thread as a clean research note.
- **Evaluation screen.** Run the built-in 40-question benchmark and see citation accuracy, refusal accuracy and latency.
- **Admin tools.** Login, health check, query log with usage statistics, and an LLM settings dialog.

## Prerequisites

1. **VS Code** — Required to open the project, edit `.env`, and run terminal commands. Download it from <https://code.visualstudio.com/> if not already installed.
2. **Docker (Docker Desktop)** — Required to build and run the app. Download and install [Docker Desktop](https://www.docker.com/products/docker-desktop/) if you do not have it yet, and make sure it is running before starting.

## Quick start (Docker)

You need [Docker Desktop](https://www.docker.com/products/docker-desktop/) running and a free [Groq API key](https://console.groq.com/).

1. Unzip the project and open a terminal in the `cehpoint-legal-assistant` folder.
2. Create your settings file:

   ```
   cp .env.example .env          # Mac / Linux
   copy .env.example .env        # Windows
   ```

3. Open `.env` and replace `PASTE_YOUR_API_KEY_HERE` with your Groq API key. Save the file.
4. Start the app:

   ```
   docker compose up -d --build
   ```

   The first build takes a few minutes while Docker prepares everything. Later starts take seconds.
5. Open <http://localhost:8000> and sign in with username `admin` and password `cehpoint123`.

The legal documents are loaded automatically the first time the app starts. Give it 15 to 20 seconds after the build finishes, then refresh the page.

## Using the app

1. **Ask.** Type a question in the chat box, for example:
   - *What is the penalty for failure to protect sensitive personal data under Section 43A of the IT Act?*
   - *What restrictions apply to processing children's personal data under the DPDP Act?*
   - *Within how many hours must cyber incidents be reported to CERT-In?*
2. **Check the source.** Click any citation pill to open the full section in the reader pane.
3. **Save your work.** Create a matter in the left panel, select it, and your questions are saved to it. Use **Pin** in the reader pane to keep a section, then **Export note** to print.
4. **Explore.** Use the library tree and search box to browse the statutes directly.
5. **Evaluate.** Open the evaluation screen to run the 40-question benchmark.

## Evaluation results

Latest saved run of the bundled benchmark (`eval/benchmark_40.json`, 32 answerable and 8 out-of-scope questions):

| Metric | Result |
| --- | --- |
| Overall pass rate | 95.0% |
| Citation hit rate (answerable questions) | 93.8% |
| Refusal accuracy (out-of-scope questions) | 100% |

## Configuration

All settings live in `.env`.

| Variable | Purpose | Default |
| --- | --- | --- |
| `LLM_API_KEY` | Your Groq API key (required) | none |
| `LLM_BASE_URL` | Any OpenAI-compatible endpoint | `https://api.groq.com/openai/v1` |
| `LLM_MODEL` | Answer model | `openai/gpt-oss-120b` |
| `LLM_REWRITER_MODEL` | Rewriter model | `openai/gpt-oss-20b` |
| `APP_USERNAME` / `APP_PASSWORD` | Web login | `admin` / `cehpoint123` |
| `SESSION_SECRET` | Key used to sign the login cookie | built-in value |

Your database, vectors and settings are stored in the `data/` folder and are kept between restarts.

## Run without Docker

Requires Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). Run from the project root with your `.env` in place:

```
uv sync
uv run uvicorn app.main:app --port 8000
```

## How it works

1. **Ingest.** PDFs in `corpus/` are split into sections, stored in SQLite (with an FTS5 keyword index) and embedded into Qdrant as 279 chunks.
2. **Retrieve.** Keyword search and meaning-based search are combined with Reciprocal Rank Fusion, filtered by a relevance gate, and re-ordered by a cross-encoder. At most five sections go forward.
3. **Generate.** The LLM returns JSON claims, each with a section id and an exact quote, using only the retrieved text.
4. **Verify.** Code confirms every quote appears word for word in the stored section. Only verified claims are shown.

### Project layout

```
app/
  main.py          FastAPI app, login, all API routes
  ingestion/       parser, chunker, ingestion pipeline
  storage/         SQLite + FTS5, embedded Qdrant
  embeddings/      bge-small encoder, bge-reranker
  retrieval/       hybrid retriever, query rewriter
  generation/      LLM client, grounded answer generator
  evaluation/      benchmark runner
  schemas/         Pydantic models
static/index.html  the web interface
corpus/            the four statute PDFs
eval/              40-question benchmark
```

### Technology

Python 3.11, FastAPI, SQLite FTS5, Qdrant (embedded), sentence-transformers (`BAAI/bge-small-en-v1.5`, `BAAI/bge-reranker-base`), OpenAI-compatible LLM API (Groq), Docker.

## Everyday commands

| Task | Command |
| --- | --- |
| Stop the app | `docker compose down` |
| Start it again | `docker compose up -d` |
| See logs | `docker compose logs -f` |
| Rebuild after changes | `docker compose up -d --build` |
| Remove the app and its image | `docker compose down --rmi local`, then delete the folder |

## Troubleshooting

- **"Cannot connect to the Docker daemon".** Open Docker Desktop and wait until it says the engine is running, then retry.
- **Compose asks for `LLM_API_KEY`.** Open `.env` and paste your Groq key on the `LLM_API_KEY=` line, then save.
- **`.env.example` is not visible.** It is a hidden file. Use `ls -a` on Mac or Linux, or turn on "Hidden items" in Windows Explorer.
- **Page does not load straight away.** Wait 15 to 20 seconds while the legal documents load, then refresh.
- **Port 8000 is busy.** Change the left side of `"8000:8000"` in `docker-compose.yml` (for example `"8080:8000"`) and open that port instead.
- **Login fails.** Use username `admin` and the password from `APP_PASSWORD` in `.env` (default `cehpoint123`).
- **Answers report an authentication error.** Check that the API key in `.env` is correct, then run `docker compose up -d --build`.