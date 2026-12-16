# Project Specification: Cited Legal Research Assistant (Indian IT & Data Protection Law)

> **Usage Instruction for AI Assistant:** Treat this document as the single source of truth for architecture, constraints, edge-case guardrails, file layout, and daily deliverables. Every code snippet, schema, prompt, and configuration must strictly adhere to the specifications below without introducing unnecessary dependencies, hardcoded secrets, or out-of-scope features.

## 1. Core Objective & Scope

Build an installable, self-hosted legal research assistant for law-firm associates (Cehpoint assignment) that answers questions strictly from uploaded Indian bare Acts and rules with exact, verifiable section citations, clickable source text, matter-based research threads, and honest refusals when the corpus does not support an answer.

### In Scope

* **Library & Parser:** Upload bare Acts and rules (PDF or HTML from India Code / e-Gazette), parse into structured sections with numbers and headings, and display a hierarchical Section Tree with instant search.

* **Hybrid Retrieval & Grounded Q&A:** Combine keyword search (SQLite FTS5) and local vector embeddings (`BAAI/bge-small-en-v1.5` via Qdrant embedded mode) with an OpenAI-compatible LLM endpoint. Every answer must quote section numbers and link directly to the exact statutory text.

* **Strict Refusal ("Not Found"):** When retrieved text does not support an answer, explicitly refuse without hallucinating while displaying the closest matching sections.

* **Research Threads (Matter Management):** Save Q&A pairs and pinned sections per client matter; export/print any thread as a clean printable research note (`@media print`).

* **Evaluation Screen:** Run a bundled 40-question evaluation set (`eval/eval_40.json`) paired with expected `(act_slug, section_num)` targets and report citation accuracy (target: $\ge 80\%$) and refusal rate.

* **Admin, Auth & Observability:** Session-based user login, editable settings file/screen for the LLM endpoint (`base_url`, `api_key`, `model`), health check endpoint, and query/latency/error logs.

### Out of Scope (Strictly Excluded)

* Case law, court judgments, and precedents.

* Public legal advice features.

* Indian or foreign laws outside IT and data protection (no IPC/BNS, CrPC/BNSS, GDPR, tax, or property law).

## 2. Technology Stack & Architecture

* **Backend:** Python 3.11+ with **FastAPI** (managed with `uv`).

* **Database & Full-Text Search:** **SQLite** with **FTS5** virtual tables (single file `data/legal_assistant.db`, zero external DB server).

* **Vector Search:** **Qdrant** running in local embedded disk mode (`QdrantClient(path="data/qdrant_db")`) + **`sentence-transformers`** (`BAAI/bge-small-en-v1.5`, pre-cached inside the Docker image during build).

* **Unified LLM Client:** Standard `openai` Python SDK (`AsyncOpenAI(base_url=..., api_key=...)`) configured via `data/settings.json` (initialized from `config/settings.example.json` / `.env`).

  * **Development & Demo Default:** Native local **Ollama** (`http://host.docker.internal:11434/v1`, model `qwen3:8b` or `qwen3:4b`, with `extra_body={"think": False}` to disable thinking tokens).

  * **Reviewer Fallback:** Any OpenAI-compatible cloud API (Groq, OpenAI, OpenRouter) configurable via `.env` or the browser Settings tab without restarting Docker.

* **Frontend:** Server-served lightweight **HTML5, CSS3, and Vanilla JavaScript** (modular JS/CSS files with `@media print` stylesheet for printable research notes).

* **Packaging:** Single-command `docker compose up -d` (must install cleanly on a fresh machine from `README.md` alone in **under 15 minutes**).

## 3. Preloaded Core Corpus (4 Documents)

1. **Information Technology Act, 2000** (`act_slug`: `it-act-2000`)

2. **Digital Personal Data Protection Act, 2023** (`act_slug`: `dpdp-2023`)

3. **IT (Intermediary Guidelines and Digital Media Ethics Code) Rules, 2021** (`act_slug`: `it-intermediary-rules-2021`)

4. **IT (Reasonable Security Practices and Procedures and Sensitive Personal Data or Information) Rules, 2011** (`act_slug`: `it-spdi-rules-2011`)

## 4. Mandatory Engineering Guardrails (Preventing Future Failures)

1. **Composite Section Keys:**

   * Overlapping section numbers exist across Acts (e.g., Section 4, 5, 6, 8 exist in both `it-act-2000` and `dpdp-2023`).

   * Always identify sections by the composite key `(act_slug, section_num)` (e.g., `dpdp-2023:8` vs `it-act-2000:8`).

2. **Alphanumeric Indian Statutory Numbering & Header Stripping:**

   * Bare Act parsers must strip repeated page headers/footers and footnotes before splitting.

   * Section regex must match standard and alphanumeric Indian section numbers: `43`, `43A`, `66A`, `66F`, `69A`, `79`, and rule numbers (`Rule 3`, `Rule 4`).

   * Capture `Chapter` / `Part` hierarchy so the Library displays a true nested Section Tree.

3. **Sub-Section Chunking for Long Provisions:**

   * Long provisions (e.g., IT Act Section 79 or Intermediary Rules Rule 3) must be chunked at the clause/sub-section level (\~350–500 tokens with overlap).

   * Prepend `[Act Title | Section X: Heading]` to every chunk prior to embedding, and map all sub-chunks back to the parent `section_id`.

4. **Canonical Citation Tags & Post-Generation Verification:**

   * Prompt the LLM to return structured JSON with inline canonical citation tags formatted strictly as `[[act_slug:section_num]]` (e.g., `[[it-act-2000:43A]]`).

   * Run a deterministic Python verification pass on every response: extract all `[[act_slug:section_num]]` tags, verify each exists in SQLite, strip/flag any unverified tag, and render verified tags as clickable links that open the exact section text in the viewer.

   * If zero valid citations survive verification, automatically convert the response into a Refusal.

5. **Two-Stage Refusal Gate:**

   * **Stage 1 (Retrieval Score Floor):** If the top hybrid retrieval score falls below the calibrated threshold, bypass the LLM entirely and immediately return a Refusal response showing the top 3 closest retrieved sections.

   * **Stage 2 (LLM Grounding Check):** Instruct the LLM to return `"status": "not_found"` if the retrieved sections do not explicitly answer the question. Always attach the top 3 closest sections to every refusal card.

6. **Zero-Secrets & Clean Install Discipline:**

   * Never hardcode or commit API keys, `.env`, or `data/settings.json`. Ship `.env.example` and `config/settings.example.json`.

   * Use CPU-only PyTorch in `Dockerfile` (`--index-url https://download.pytorch.org/whl/cpu`) and pre-download `BAAI/bge-small-en-v1.5` during `docker build` so `docker compose up -d` starts offline in seconds.

   * Include `extra_hosts: ["host.docker.internal:host-gateway"]` in `docker-compose.yml` so Linux, macOS, and Windows containers can reach host Ollama seamlessly.

7. **Evaluation Rate-Limit Protection:**

   * Run the 40-question evaluation with configurable concurrency/delay and exponential backoff retry on HTTP `429`, saving run results to SQLite so progress and metrics persist across reloads.

## 5. Feature Specifications: Library Browser & Research Threads

### 5.1 Library Browser (Section Tree + FTS5 Search + Upload)

* **Backend (`app/routers/library.py`):**

  * `GET /api/library/tree`: Queries `documents` and `sections` in SQLite, grouping sections by `act_slug` and `chapter` to render a collapsible tree (`Act -> Chapter -> Section Number + Heading`).

  * `GET /api/library/sections/{section_id}`: Returns full bare Act text for a single section (used by both the tree reader pane and clickable `[[act_slug:section_num]]` citation links).

  * `GET /api/library/search?q=...`: Executes a fast SQLite `FTS5` keyword search across section headings and body text to filter/jump to sections without invoking the LLM.

  * `POST /api/library/upload`: Accepts `.html` or `.pdf` bare Acts uploaded by the user/reviewer, parses sections, inserts into SQLite + FTS5, and embeds chunks into Qdrant.

* **Frontend (`static/js/library.js`, `static/css/app.css`):**

  * Two-pane layout: left sidebar with instant search input + collapsible Act/Chapter/Section tree; right reading pane displaying exact statutory text, metadata, and a **"Pin to Thread"** action button.

### 5.2 Research Threads, Pinning & Printable Research Note

* **Backend (`app/routers/threads.py`):**

  * `GET /api/threads` & `POST /api/threads`: Create and list matter-specific research threads (e.g., *"Matter #104: Intermediary Safe Harbor Audit"*).

  * `GET /api/threads/{thread_id}`: Fetches all saved Q&A messages and pinned sections belonging to that matter.

  * `POST /api/threads/{thread_id}/pin` & `DELETE /api/threads/{thread_id}/pin/{section_id}`: Attaches or removes a cited/browsed section (`(act_slug, section_num)`) to a specific thread.

  * `GET /threads/{thread_id}/print`: Renders `templates/print_note.html`, a clean standalone research memo combining the matter title, timestamp, saved Q&A pairs, and full statutory text of pinned sections.

* **Frontend (`static/js/threads.js`, `static/css/print.css`, `templates/print_note.html`):**

  * `threads.js` manages switching active matters, saving Q&A exchanges into a thread, and clicking **"Pin Section"** next to any citation or library section.

  * `print.css` uses `@media print` rules to hide navigation bars, sidebars, and buttons—turning browser print (`window.print()`) into a clean law-firm research note with zero extra PDF generation dependencies.

## 6. SQLite Data Model (`data/legal_assistant.db`)

* `documents`: `id`, `act_slug` (UNIQUE), `title`, `short_name`, `doc_type` (`act` | `rules`), `source_filename`, `uploaded_at`

* `sections`: `id`, `document_id`, `act_slug`, `chapter`, `section_num`, `heading`, `body_text`, `order_index` (UNIQUE on `(act_slug, section_num)`)

* `sections_fts`: FTS5 virtual table indexing `act_slug`, `section_num`, `heading`, `body_text`

* `threads`: `id`, `matter_name`, `title`, `created_at`, `updated_at`

* `messages`: `id`, `thread_id`, `role` (`user` | `assistant`), `content`, `status` (`answered` | `not_found`), `citations_json`, `closest_sections_json`, `latency_ms`, `created_at`

* `pinned_sections`: `id`, `thread_id`, `section_id`, `note`, `created_at`

* `query_logs`: `id`, `question`, `status`, `cited_sections`, `latency_ms`, `error_message`, `created_at`

* `eval_runs`: `id`, `run_at`, `total_questions`, `citation_accuracy`, `refusal_accuracy`, `avg_latency_ms`, `details_json`

## 7. Repository Directory Layout

```
cehpoint-legal-assistant/
├── app/
│   ├── main.py                  # FastAPI entry point, lifespan corpus loader, auth middleware
│   ├── config.py                # Settings loader/saver (data/settings.json + env)
│   ├── db.py                    # SQLite + FTS5 schema, CRUD helpers, Qdrant client
│   ├── parser.py                # India Code HTML & PyMuPDF bare Act section parser
│   ├── retriever.py             # Hybrid search (FTS5 + Qdrant RRF) + two-stage refusal gate
│   ├── llm_client.py            # Unified OpenAI-compatible client + [[ACT:SEC]] verifier
│   ├── evaluator.py             # 40-question benchmark runner & accuracy scorer
│   └── routers/
│       ├── auth.py              # Session login/logout routes
│       ├── ask.py               # Grounded Q&A endpoint
│       ├── library.py           # Section tree, FTS5 search, single section view, upload
│       ├── threads.py           # Matter threads, section pinning, printable note route
│       ├── eval.py              # 40-question benchmark runner & accuracy report API
│       └── admin.py             # Settings file editor & usage/latency logs API
├── templates/
│   ├── index.html               # Main workspace (Ask, Library, Threads, Eval, Settings)
│   ├── login.html               # Simple session login screen
│   └── print_note.html          # Standalone printable research memo template
├── static/
│   ├── css/
│   │   ├── app.css              # Main layout & two-pane library/thread styles
│   │   └── print.css            # @media print rules for clean research note export
│   └── js/
│       ├── ask.js               # Q&A rendering + clickable citation modal/drawer
│       ├── library.js           # Collapsible section tree + live FTS5 filter + upload
│       ├── threads.js           # Matter selector, pinning sections, print trigger
│       └── eval_admin.js        # 40-Q eval runner + settings & latency logs UI
├── config/
│   └── settings.example.json    # Default safe config (Ollama + cloud fallback template)
├── corpus/                      # Preloaded bare Acts & rules (HTML/PDF)
├── eval/
│   └── eval_40.json             # 40 benchmark questions with expected act_slug + section_num
├── tests/
│   ├── test_parser.py
│   ├── test_citation_checker.py
│   └── test_refusal.py
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── .env.example
├── README.md
└── CHANGELOG.md

```

## 8. 5-Day Execution Roadmap

* **Day 1 (Corpus & Thin Slice):**

  * Scaffold project directory, `pyproject.toml`, `app/db.py` (SQLite + FTS5 schema), and embedded Qdrant store.

  * Build `app/parser.py` and ingest the 4 core bare Acts/rules into structured sections.

  * Deliver basic end-to-end Q&A (`app/routers/ask.py`) returning 1 cited answer on a basic web page.

* **Day 2 (Hybrid Retrieval & Grounding Guardrails):**

  * Tune sub-section chunking and Reciprocal Rank Fusion (RRF) in `app/retriever.py` combining FTS5 keyword + Qdrant dense vector scores.

  * Implement strict `[[act_slug:section_num]]` citation verification in `app/llm_client.py` and the two-stage refusal gate with top 3 closest sections.

* **Day 3 (Library UI, Research Threads & 40-Question Eval Set):**

  * Build `app/routers/library.py` and `static/js/library.js` for the collapsible Act $\rightarrow$ Chapter $\rightarrow$ Section tree and instant search.

  * Build `app/routers/threads.py`, `static/js/threads.js`, `templates/print_note.html`, and `static/css/print.css` for matter threads, section pinning, and printable notes.

  * Author `eval/eval_40.json` (32–34 answerable questions across all 4 documents + 6–8 out-of-scope refusal test questions).

* **Day 4 (Docker Packaging, Evaluation Screen & Tests):**

  * Finalize `Dockerfile` (CPU PyTorch + pre-cached embedding model) and `docker-compose.yml` with automatic corpus preloading on startup.

  * Build `app/routers/eval.py`, `app/routers/admin.py`, `app/routers/auth.py`, and `static/js/eval_admin.js` (Evaluation UI, session login `admin`/`admin123`, Settings screen, and Usage/Latency Logs).

  * Write and pass `pytest` tests (`test_parser.py`, `test_citation_checker.py`, `test_refusal.py`).

* **Day 5 (Manual Audit, Docs & Release):**

  * Manually verify 20 generated answers against the bare Act text and fix any citation edge cases.

  * Write `README.md` (install, configure, use, troubleshoot, uninstall) and `CHANGELOG.md`.

  * Test a clean-machine install from `README.md` alone (<15 mins), record the 5–8 minute demo video, package the versioned release `.zip`, and upload to Google Drive.

## 9. Grading Rubric Targets

* **Clean Install & End-to-End Execution (25%):** Runs from `README.md` alone on a clean machine in <15 minutes with sample data preloaded and zero manual fixes.

* **Real-World Utility (20%):** Verifiable section citations, clickable statutory text, saved matter threads, printable notes.

* **Code Quality & Structure (20%):** Clean layout, input validation, zero secrets in repo, zero dead/unexplained boilerplate.

* **UX & Writing Quality (15%):** Consistent UI, helpful empty/refusal states, plain precise legal wording.

* **Reliability, Tests & Observability (10%):** Passing `pytest` suite, clear logs, health status view, visible error handling.

* **Documentation & Demo (10%):** Complete `README.md`, `CHANGELOG.md`, and an honest 5–8 minute install + walkthrough demo video.