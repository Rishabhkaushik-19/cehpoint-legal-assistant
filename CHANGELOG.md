# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/), and the project uses [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-20

First release.

### Added

- **Statute library** for four documents: IT Act 2000, DPDP Act 2023, Intermediary Rules 2021 and CERT-In Directions 2022 (201 sections in total), loaded automatically on first start.
- **Section parser** for PDF and HTML Acts with header and footnote cleaning, letter-suffixed section numbers (for example 43A, 66F), chapter tracking and a dedicated parser for the CERT-In clauses.
- **Hybrid retrieval** combining SQLite FTS5 keyword search and Qdrant vector search with Reciprocal Rank Fusion, Act detection, exact section-reference lookup and a cross-encoder reranker.
- **Query rewriter** that turns everyday wording into statutory search terms.
- **Cited answers.** The LLM returns claims with section ids and exact quotes, and every quote is verified word for word against the stored text before display.
- **Two-stage refusal**: a retrieval relevance gate before the LLM and a quote-verification check after it.
- **Library interface** with Act, Chapter and Section tree, instant search, reader pane and upload of your own PDF or HTML Acts.
- **Research threads** with saved question-and-answer pairs, pinned sections with notes and a printable research note.
- **Evaluation screen** running a 40-question benchmark (32 answerable, 8 out of scope) with hit rate, precision, recall, refusal accuracy and latency.
- **Admin features**: cookie login, health endpoint, query log with usage statistics and an LLM settings dialog.
- **Docker packaging** with a multi-stage build, CPU-only PyTorch, both embedding models pre-downloaded in the image, and one-command start with `docker compose up -d --build`.
- **Configuration** through a single `.env` file created from `.env.example`.
- **Documentation**: `README.md` quick-start guide and this changelog.