import hashlib
import hmac
import json
import os
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.embeddings.encoder import EmbeddingService
from app.embeddings.reranker import LegalReranker
from app.generation.generator import LegalRAGGenerator
from app.generation.llm import LLMConfig, OpenAICompatibleLLM, load_llm_config, save_llm_config
from app.ingestion.pipeline import ingest_file, preload_corpus_if_empty
from app.retrieval.hybrid import HybridLegalRetriever
from app.schemas.rag import ChatRequest, ChatResponse
from app.storage.qdrant_store import QdrantStore
from app.storage.sqlite_db import delete_thread, get_connection, init_db, search_sections_fts
from app.evaluation.runner import load_benchmark_dataset, load_latest_report, run_evaluation
from app.retrieval.rewriter import StatutoryQueryRewriter

load_dotenv()

CORPUS_DIR = Path("corpus")
STATIC_DIR = Path("static")

APP_USERNAME = os.getenv("APP_USERNAME", "admin")
APP_PASSWORD = os.getenv("APP_PASSWORD", "cehpoint123")
SESSION_SECRET = os.getenv("SESSION_SECRET", "cehpoint-legal-secret-key-2026")
COOKIE_NAME = "cehpoint_session"


def _make_session_token(username: str) -> str:
    sig = hmac.new(SESSION_SECRET.encode(), username.encode(), hashlib.sha256).hexdigest()
    return f"{username}:{sig}"


def _verify_session_token(token: str | None) -> str | None:
    if not token or ":" not in token:
        return None
    username, _ = token.split(":", 1)
    expected = _make_session_token(username)
    if hmac.compare_digest(token, expected):
        return username
    return None


class LoginRequest(BaseModel):
    username: str
    password: str


class ThreadCreate(BaseModel):
    matter_title: str
    client_ref: str = ""


class PinCreate(BaseModel):
    thread_id: int
    act_slug: str
    section_num: str
    note: str = ""


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    conn = get_connection()
    embedder = EmbeddingService()
    reranker = LegalReranker()
    qdrant = QdrantStore(vector_size=embedder.dimension)

    preload_summary = preload_corpus_if_empty(CORPUS_DIR, conn, embedder, qdrant)
    if preload_summary:
        print(f"[Startup] Preloaded {len(preload_summary)} corpus documents.")

    from openai import OpenAI

    llm_cfg = load_llm_config()
    rewrite_client = (
        OpenAI(base_url=llm_cfg.base_url, api_key=llm_cfg.api_key)
        if llm_cfg.api_key
        else None
    )

    rewriter_model = (
        os.getenv("LLM_REWRITER_MODEL")
        or os.getenv("LLM_MODEL")
        or "openai/gpt-oss-120b"
    ).strip()

    rewriter = (
        StatutoryQueryRewriter(client=rewrite_client, model=rewriter_model)
        if rewrite_client
        else None
    )

    retriever = HybridLegalRetriever(
        conn, embedder, qdrant, reranker=reranker, rewriter=rewriter
    )
    llm = OpenAICompatibleLLM()
    generator = LegalRAGGenerator(conn, retriever, llm)

    app.state.conn = conn
    app.state.embedder = embedder
    app.state.qdrant = qdrant
    app.state.retriever = retriever
    app.state.generator = generator

    yield

    conn.close()
    qdrant.client.close()


app = FastAPI(
    title="Cehpoint Legal Research Assistant",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def auth_middleware(request: Request, call_next):
    path = request.url.path
    public_paths = {"/", "/api/login", "/api/logout", "/api/health", "/api/me"}
    if path in public_paths or path.startswith("/static") or path.startswith("/docs") or path.startswith("/openapi"):
        return await call_next(request)

    if path.startswith("/api/"):
        user = _verify_session_token(request.cookies.get(COOKIE_NAME))
        if not user:
            return JSONResponse(status_code=401, content={"detail": "Authentication required"})
        request.state.user = user

    return await call_next(request)


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return {"status": "ok", "message": "Cehpoint Legal Research Assistant API is running."}


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    conn = app.state.conn
    doc_count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    sec_count = conn.execute("SELECT COUNT(*) FROM sections").fetchone()[0]
    return {
        "status": "healthy",
        "documents_indexed": doc_count,
        "sections_indexed": sec_count,
        "embedding_model": app.state.embedder.model_name,
    }


# ---------------------------------------------------------------------------
# User Authentication
# ---------------------------------------------------------------------------
@app.get("/api/me")
def get_current_user(request: Request) -> dict[str, Any]:
    user = _verify_session_token(request.cookies.get(COOKIE_NAME))
    return {"authenticated": bool(user), "username": user}


@app.post("/api/login")
def login(payload: LoginRequest, response: Response) -> dict[str, Any]:
    if not (
        hmac.compare_digest(payload.username.strip(), APP_USERNAME)
        and hmac.compare_digest(payload.password, APP_PASSWORD)
    ):
        raise HTTPException(status_code=401, detail="Invalid username or password")

    token = _make_session_token(APP_USERNAME)
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=60 * 60 * 24 * 7,
    )
    return {"authenticated": True, "username": APP_USERNAME}


@app.post("/api/logout")
def logout(response: Response) -> dict[str, str]:
    response.delete_cookie(COOKIE_NAME)
    return {"status": "logged_out"}


# ---------------------------------------------------------------------------
# Grounded Q&A Chat
# ---------------------------------------------------------------------------
@app.post("/api/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest) -> ChatResponse:
    conn = app.state.conn
    generator: LegalRAGGenerator = app.state.generator

    try:
        response = generator.answer(req)
    except Exception as exc:
        conn.execute(
            """
            INSERT INTO query_logs (question, status, latency_ms, model_used, cited_count, error_detail)
            VALUES (?, 'error', 0, ?, 0, ?)
            """,
            (req.question, load_llm_config().model, str(exc)[:500]),
        )
        conn.commit()
        raise HTTPException(status_code=500, detail=f"Generation failed: {exc}")

    with conn:
        conn.execute(
            """
            INSERT INTO query_logs (question, status, latency_ms, model_used, cited_count)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                req.question,
                response.status,
                response.latency_ms,
                response.model_used,
                len(response.citations),
            ),
        )

        if req.thread_id is not None:
            thread_exists = conn.execute(
                "SELECT 1 FROM threads WHERE id = ?", (req.thread_id,)
            ).fetchone()
            if thread_exists:
                conn.execute(
                    """
                    INSERT INTO thread_messages (thread_id, question, answer_markdown, status, citations_json)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        req.thread_id,
                        req.question,
                        response.answer_markdown,
                        response.status,
                        json.dumps([c.model_dump() for c in response.citations]),
                    ),
                )
                conn.execute(
                    "UPDATE threads SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                    (req.thread_id,),
                )

    return response


# ---------------------------------------------------------------------------
# Statute Library & Search
# ---------------------------------------------------------------------------
@app.get("/api/documents")
def list_documents() -> list[dict[str, Any]]:
    rows = app.state.conn.execute(
        """
        SELECT id, act_slug, title, filename, source_type, section_count, uploaded_at
        FROM documents
        ORDER BY id ASC
        """
    ).fetchall()
    return [dict(r) for r in rows]


@app.get("/api/documents/{act_slug}/sections")
def list_document_sections(act_slug: str) -> list[dict[str, Any]]:
    rows = app.state.conn.execute(
        """
        SELECT id, act_slug, chapter, section_num, heading, order_index
        FROM sections
        WHERE act_slug = ?
        ORDER BY order_index ASC
        """,
        (act_slug,),
    ).fetchall()
    if not rows:
        raise HTTPException(status_code=404, detail="Act not found")
    return [dict(r) for r in rows]


@app.get("/api/sections/{act_slug}/{section_num:path}")
def get_section_detail(act_slug: str, section_num: str) -> dict[str, Any]:
    row = app.state.conn.execute(
        """
        SELECT s.id, s.act_slug, d.title AS act_title, s.chapter,
               s.section_num, s.heading, s.body_text
        FROM sections s
        JOIN documents d ON s.act_slug = d.act_slug
        WHERE s.act_slug = ? AND s.section_num = ?
        """,
        (act_slug, section_num),
    ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Section not found")
    return dict(row)


@app.get("/api/search")
def search_library(q: str, limit: int = 10) -> list[dict[str, Any]]:
    if not q.strip():
        return []
    return search_sections_fts(app.state.conn, q, limit=limit)


@app.post("/api/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    title: str | None = Form(None),
) -> dict[str, Any]:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".pdf", ".html", ".htm"}:
        raise HTTPException(status_code=400, detail="Only .pdf and .html/.htm files are supported.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = Path(tmp.name)

    try:
        safe_name = Path(file.filename or tmp_path.name).name
        target_path = tmp_path.parent / safe_name
        tmp_path.rename(target_path)
        summary = ingest_file(
            target_path,
            app.state.conn,
            app.state.embedder,
            app.state.qdrant,
            title=title.strip() if title else None,
        )
        return {"status": "indexed", **summary}
    finally:
        if "target_path" in locals() and target_path.exists():
            target_path.unlink()
        elif tmp_path.exists():
            tmp_path.unlink()


# ---------------------------------------------------------------------------
# Research Matter Threads & Pinned Sections
# ---------------------------------------------------------------------------
@app.get("/api/threads")
def list_threads() -> list[dict[str, Any]]:
    rows = app.state.conn.execute(
        """
        SELECT id, matter_title, client_ref, created_at, updated_at
        FROM threads
        ORDER BY updated_at DESC
        """
    ).fetchall()
    return [dict(r) for r in rows]


@app.post("/api/threads")
def create_thread(payload: ThreadCreate) -> dict[str, Any]:
    conn = app.state.conn
    with conn:
        cur = conn.execute(
            "INSERT INTO threads (matter_title, client_ref) VALUES (?, ?)",
            (payload.matter_title.strip(), payload.client_ref.strip()),
        )
        thread_id = cur.lastrowid
    row = conn.execute("SELECT * FROM threads WHERE id = ?", (thread_id,)).fetchone()
    return dict(row)


@app.get("/api/threads/{thread_id}")
def get_thread_detail(thread_id: int) -> dict[str, Any]:
    conn = app.state.conn
    thread = conn.execute("SELECT * FROM threads WHERE id = ?", (thread_id,)).fetchone()
    if not thread:
        raise HTTPException(status_code=404, detail="Thread not found")

    messages = conn.execute(
        """
        SELECT id, question, answer_markdown, status, citations_json, created_at
        FROM thread_messages
        WHERE thread_id = ?
        ORDER BY id ASC
        """,
        (thread_id,),
    ).fetchall()

    pins = conn.execute(
        """
        SELECT p.id, p.act_slug, d.title AS act_title, p.section_num,
               s.heading, s.body_text, p.note, p.pinned_at
        FROM pinned_sections p
        JOIN documents d ON p.act_slug = d.act_slug
        LEFT JOIN sections s ON p.act_slug = s.act_slug AND p.section_num = s.section_num
        WHERE p.thread_id = ?
        ORDER BY p.pinned_at DESC
        """,
        (thread_id,),
    ).fetchall()

    return {
        "thread": dict(thread),
        "messages": [dict(m) for m in messages],
        "pins": [dict(p) for p in pins],
    }


@app.delete("/api/threads/{thread_id}")
def delete_thread_endpoint(thread_id: int) -> dict[str, Any]:
    if not delete_thread(app.state.conn, thread_id):
        raise HTTPException(status_code=404, detail="Thread not found")
    return {"status": "deleted", "thread_id": thread_id}


@app.post("/api/pins")
def pin_section(payload: PinCreate) -> dict[str, Any]:
    conn = app.state.conn
    with conn:
        conn.execute(
            """
            INSERT INTO pinned_sections (thread_id, act_slug, section_num, note)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(thread_id, act_slug, section_num) DO UPDATE SET note = excluded.note
            """,
            (payload.thread_id, payload.act_slug, payload.section_num, payload.note.strip()),
        )
    return {"status": "pinned"}


@app.delete("/api/pins/{pin_id}")
def unpin_section(pin_id: int) -> dict[str, str]:
    with app.state.conn:
        app.state.conn.execute("DELETE FROM pinned_sections WHERE id = ?", (pin_id,))
    return {"status": "unpinned"}


# ---------------------------------------------------------------------------
# Settings & Usage Analytics
# ---------------------------------------------------------------------------
@app.get("/api/settings")
def get_settings() -> dict[str, Any]:
    cfg = load_llm_config()
    masked_key = f"{cfg.api_key[:4]}...{cfg.api_key[-4:]}" if len(cfg.api_key) > 8 else ("***" if cfg.api_key else "")
    return {
        "base_url": cfg.base_url,
        "api_key_masked": masked_key,
        "has_api_key": bool(cfg.api_key),
        "api_key_managed_by_env": bool(os.getenv("LLM_API_KEY")),
        "model": cfg.model,
        "temperature": cfg.temperature,
    }


@app.post("/api/settings")
def update_settings(payload: LLMConfig) -> dict[str, str]:
    current = load_llm_config()
    if os.getenv("LLM_API_KEY") or not payload.api_key or payload.api_key.endswith("***") or "..." in payload.api_key:
        payload.api_key = current.api_key
    save_llm_config(payload)
    return {"status": "saved", "api_key_note": "API key is managed via .env" if os.getenv("LLM_API_KEY") else "Session updated"}


@app.get("/api/analytics")
def get_analytics() -> dict[str, Any]:
    conn = app.state.conn
    totals = conn.execute(
        """
        SELECT
            COUNT(*) AS total_queries,
            COALESCE(SUM(CASE WHEN status = 'answered' THEN 1 ELSE 0 END), 0) AS answered_count,
            COALESCE(SUM(CASE WHEN status = 'not_found' THEN 1 ELSE 0 END), 0) AS not_found_count,
            COALESCE(SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END), 0) AS error_count,
            COALESCE(ROUND(AVG(CASE WHEN latency_ms > 0 THEN latency_ms END), 0), 0) AS avg_latency_ms
        FROM query_logs
        """
    ).fetchone()

    recent = conn.execute(
        """
        SELECT id, question, status, latency_ms, model_used, cited_count, created_at
        FROM query_logs
        ORDER BY id DESC
        LIMIT 25
        """
    ).fetchall()

    return {
        "summary": dict(totals),
        "recent_queries": [dict(r) for r in recent],
    }
# ---------------------------------------------------------------------------
# 40-Question Evaluation Benchmark
# ---------------------------------------------------------------------------
@app.get("/api/evaluation/dataset")
def get_evaluation_dataset() -> list[dict[str, Any]]:
    return load_benchmark_dataset()


@app.get("/api/evaluation/latest")
def get_latest_evaluation() -> dict[str, Any]:
    report = load_latest_report()
    if not report:
        return {"summary": None, "results": []}
    return report


@app.post("/api/evaluation/run")
def execute_evaluation(limit: int | None = None) -> dict[str, Any]:
    try:
        return run_evaluation(app.state.generator, limit=limit)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {exc}")