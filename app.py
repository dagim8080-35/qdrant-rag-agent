"""FastAPI backend for the Qdrant Cloud LlamaIndex RAG + integrating FunctionAgent."""

from __future__ import annotations

import asyncio
import os
import re
import uuid
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

import uvicorn
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.llms.llm import LLM
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient

import agent as rag_agent
import db as rag_db
import quiz as rag_quiz
import rag

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
WEB_OUT_DIR = APP_DIR / "web" / "out"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_FILES_PER_UPLOAD = 10
MAX_SESSIONS = 50
SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
THREAD_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")

CSP_HEADER = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "frame-ancestors 'none'; "
    "form-action 'self'"
)

CSP_NEXT_EXPORT_HEADER = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline'; "
    "font-src 'self' data:; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "frame-ancestors 'none'; "
    "form-action 'self'"
)


class IngestRequest(BaseModel):
    rebuild: bool = False


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    session_id: str | None = None
    thread_id: str | None = Field(default=None, max_length=128)
    mode: Literal["rag", "agent"] = "rag"


class ThreadCreateRequest(BaseModel):
    thread_id: str | None = Field(default=None, max_length=128)
    title: str = Field(default="New Conversation", max_length=256)
    mode: Literal["rag", "agent"] = "agent"


class ThreadUpdateRequest(BaseModel):
    title: str | None = Field(default=None, max_length=256)
    status: Literal["regular", "archived"] | None = None
    mode: Literal["rag", "agent"] | None = None


class ThreadMessageAppendRequest(BaseModel):
    parentId: str | None = None
    message: dict[str, Any]


class ResetChatRequest(BaseModel):
    session_id: str = Field(..., min_length=8, max_length=64)


class QuizGenerateRequest(BaseModel):
    topic: str = Field(default="", max_length=300)
    num_questions: int = Field(default=5, ge=3, le=15)
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    source_file: str | None = Field(default=None, max_length=260)


class QuizSubmitRequest(BaseModel):
    quiz_id: str = Field(..., min_length=6, max_length=64)
    answers: dict[str, int] = Field(default_factory=dict)
    duration_seconds: float = Field(default=0.0, ge=0.0, le=86400.0)


def load_runtime_config() -> rag.RagConfig:
    """Load config from qdrant_rag/.env and resolve relative paths against qdrant_rag/."""
    cfg = rag.RagConfig.from_env(APP_DIR / ".env")
    data_dir = cfg.data_dir
    if not data_dir.is_absolute():
        data_dir = (APP_DIR / data_dir).resolve()
    local_path = cfg.qdrant_local_path
    if local_path is not None and not local_path.is_absolute():
        local_path = (APP_DIR / local_path).resolve()
    return replace(cfg, data_dir=data_dir, qdrant_local_path=local_path)


def _safe_filename(raw_name: str | None) -> str:
    try:
        return rag.validate_data_filename(raw_name or "")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _validate_session_id(session_id: str | None) -> str:
    if not session_id:
        return uuid.uuid4().hex
    clean = session_id.strip()
    if not SESSION_ID_RE.match(clean):
        raise HTTPException(status_code=400, detail="Invalid session_id format.")
    return clean


def _validate_thread_id(thread_id: str | None) -> str:
    if not thread_id:
        raise HTTPException(status_code=400, detail="Missing thread_id.")
    clean = thread_id.strip()
    if not THREAD_ID_RE.match(clean):
        raise HTTPException(status_code=400, detail="Invalid thread_id format.")
    return clean


def _resolve_database_url(
    cfg: rag.RagConfig,
    *,
    explicit_url: str | None,
    quiz_store_path: Path | None,
    custom_config: bool,
) -> str:
    if explicit_url:
        return explicit_url
    if cfg.database_url:
        return cfg.database_url
    if quiz_store_path is not None and quiz_store_path != APP_DIR / ".quiz_history.json":
        return f"sqlite:///{quiz_store_path.with_suffix('.db').as_posix()}"
    if custom_config and cfg.qdrant_local_path is not None:
        return f"sqlite:///{(cfg.qdrant_local_path.parent / 'canova_test.db').as_posix()}"
    return f"sqlite:///{(APP_DIR / 'canova.db').as_posix()}"


def _list_data_files(data_dir: Path) -> list[dict[str, Any]]:
    if not data_dir.exists():
        return []
    try:
        files = rag.discover_files(data_dir)
    except ValueError:
        return []
    return [
        {
            "name": str(path.relative_to(data_dir)).replace("\\", "/"),
            "size_bytes": path.stat().st_size,
        }
        for path in files
    ]


def _evict_if_full(store: dict[str, Any]) -> None:
    if len(store) >= MAX_SESSIONS:
        oldest = next(iter(store))
        store.pop(oldest, None)


def create_app(
    config: rag.RagConfig | None = None,
    *,
    client: QdrantClient | None = None,
    llm: LLM | None = None,
    embed_model: BaseEmbedding | None = None,
    quiz_store_path: Path | None = APP_DIR / ".quiz_history.json",
    database_url: str | None = None,
    serve_next_export: bool = True,
) -> FastAPI:
    """Create the FastAPI application with optional injected dependencies for testing."""
    cfg = config or load_runtime_config()
    owns_client = client is None
    resolved_db_url = _resolve_database_url(
        cfg,
        explicit_url=database_url,
        quiz_store_path=quiz_store_path,
        custom_config=config is not None,
    )
    db_manager = rag_db.DatabaseManager(resolved_db_url)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if client is not None:
            app.state.qdrant_client = client
        try:
            yield
        finally:
            if owns_client and getattr(app.state, "qdrant_client", None) is not None:
                app.state.qdrant_client.close()
            db_manager.close()

    app = FastAPI(title="Canova · AI Study Companion", lifespan=lifespan)
    use_next_export = serve_next_export and (WEB_OUT_DIR / "index.html").is_file()
    app.state.config = cfg
    app.state.qdrant_client = client
    app.state.llm = llm
    app.state.embed_model = embed_model
    app.state.db = db_manager
    app.state.chat_sessions: dict[str, Any] = {}
    app.state.agent_sessions: dict[str, rag_agent.RagAgentSession] = {}
    app.state.quiz_store = rag_quiz.QuizHistoryStore(
        path=quiz_store_path, db=db_manager
    )

    allowed_origins = [
        o.strip()
        for o in os.getenv(
            "ALLOWED_ORIGINS", "http://127.0.0.1:3000,http://localhost:3000"
        ).split(",")
        if o.strip()
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "DELETE"],
        allow_headers=["Content-Type"],
    )

    def get_client() -> QdrantClient:
        if app.state.qdrant_client is None:
            app.state.qdrant_client = rag.create_qdrant_client(app.state.config)
        return app.state.qdrant_client

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = (
            CSP_NEXT_EXPORT_HEADER if use_next_export else CSP_HEADER
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    @app.get("/")
    async def index_page() -> FileResponse:
        if use_next_export:
            return FileResponse(WEB_OUT_DIR / "index.html")
        index_file = STATIC_DIR / "index.html"
        if not index_file.is_file():
            raise HTTPException(status_code=404, detail="Frontend assets not found.")
        return FileResponse(index_file)

    @app.get("/favicon.ico")
    async def favicon_asset() -> FileResponse:
        candidate = (WEB_OUT_DIR / "favicon.ico") if use_next_export else (STATIC_DIR / "favicon.ico")
        if not candidate.is_file():
            raise HTTPException(status_code=404, detail="Favicon not found.")
        return FileResponse(candidate)

    @app.get("/api/status")
    async def api_status() -> dict[str, Any]:
        active_cfg: rag.RagConfig = app.state.config
        try:
            summary = await asyncio.to_thread(rag.get_status, active_cfg, client=get_client())
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Qdrant error: {exc}") from exc
        files = _list_data_files(active_cfg.data_dir)
        db_ok = await asyncio.to_thread(db_manager.ping)
        return {
            "target": summary.target,
            "collection_name": summary.collection_name,
            "collection_exists": summary.collection_exists,
            "points_count": summary.points_count,
            "llm_model": active_cfg.gemini_model,
            "embed_model": active_cfg.gemini_embed_model,
            "files_count": len(files),
            "db_backend": db_manager.backend,
            "db_connected": db_ok,
        }

    @app.get("/api/files")
    async def api_files() -> dict[str, Any]:
        active_cfg: rag.RagConfig = app.state.config
        return {"files": _list_data_files(active_cfg.data_dir)}

    @app.post("/api/upload")
    async def api_upload(files: list[UploadFile] = File(...)) -> dict[str, Any]:
        if not files:
            raise HTTPException(status_code=400, detail="No files provided.")
        if len(files) > MAX_FILES_PER_UPLOAD:
            raise HTTPException(
                status_code=400,
                detail=f"Upload at most {MAX_FILES_PER_UPLOAD} files at once.",
            )

        active_cfg: rag.RagConfig = app.state.config
        data_root = active_cfg.data_dir.resolve()
        data_root.mkdir(parents=True, exist_ok=True)
        saved: list[dict[str, Any]] = []

        for upload in files:
            safe_name = _safe_filename(upload.filename)
            dest = (data_root / safe_name).resolve()
            if dest.parent != data_root:
                raise HTTPException(status_code=400, detail="Invalid upload destination.")

            total = 0
            chunks: list[bytes] = []
            while True:
                chunk = await upload.read(65536)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File '{safe_name}' exceeds 10 MB limit.",
                    )
                chunks.append(chunk)

            dest.write_bytes(b"".join(chunks))
            saved.append({"name": safe_name, "size_bytes": total})

        return {"uploaded": saved}

    @app.delete("/api/files/{filename}")
    async def api_delete_file(filename: str) -> dict[str, Any]:
        safe_name = _safe_filename(filename)
        active_cfg: rag.RagConfig = app.state.config
        data_root = active_cfg.data_dir.resolve()
        target = (data_root / safe_name).resolve()
        if target.parent != data_root or not target.is_file():
            raise HTTPException(status_code=404, detail="File not found.")
        target.unlink()
        try:
            removed_vectors = await asyncio.to_thread(
                rag.remove_file_vectors,
                active_cfg,
                safe_name,
                client=get_client(),
            )
        except Exception:
            removed_vectors = 0
        app.state.chat_sessions.clear()
        app.state.agent_sessions.clear()
        return {"deleted": safe_name, "removed_vectors": removed_vectors}

    @app.post("/api/ingest")
    async def api_ingest(payload: IngestRequest) -> dict[str, Any]:
        active_cfg: rag.RagConfig = app.state.config
        try:
            summary = await asyncio.to_thread(
                rag.ingest,
                active_cfg,
                rebuild=payload.rebuild,
                client=get_client(),
                llm=app.state.llm,
                embed_model=app.state.embed_model,
            )
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Ingest failed: {exc}") from exc

        app.state.chat_sessions.clear()
        return {
            "files_loaded": summary.files_loaded,
            "documents_loaded": summary.documents_loaded,
            "collection_name": summary.collection_name,
            "points_count": summary.points_count,
            "rebuilt": payload.rebuild,
            "new_files": summary.new_files,
            "updated_files": summary.updated_files,
            "skipped_files": summary.skipped_files,
            "removed_files": summary.removed_files,
        }

    @app.post("/api/chat")
    async def api_chat(payload: ChatRequest) -> dict[str, Any]:
        question = payload.message.strip()
        if not question:
            raise HTTPException(status_code=400, detail="Message must not be empty.")

        session_id = _validate_session_id(payload.session_id)
        history_key = (
            _validate_thread_id(payload.thread_id)
            if payload.thread_id
            else session_id
        )
        active_cfg: rag.RagConfig = app.state.config

        async def _load_prior_turns() -> list[tuple[str, str]]:
            turns = await asyncio.to_thread(db_manager.get_chat_history_turns, history_key)
            if turns and turns[-1] == ("user", question):
                turns = turns[:-1]
            return turns

        if payload.mode == "agent":
            agent_sessions: dict[str, rag_agent.RagAgentSession] = (
                app.state.agent_sessions
            )
            if session_id not in agent_sessions:
                _evict_if_full(agent_sessions)
                session_obj = rag_agent.RagAgentSession(
                    active_cfg,
                    client=get_client(),
                    llm=app.state.llm,
                    embed_model=app.state.embed_model,
                )
                prior_turns = await _load_prior_turns()
                if prior_turns:
                    session_obj.hydrate_history(prior_turns)
                agent_sessions[session_id] = session_obj
            try:
                turn = await agent_sessions[session_id].run_turn(question)
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"Agent failed: {exc}") from exc

            return {
                "session_id": session_id,
                "mode": "agent",
                "answer": turn.answer,
                "tool_calls": [
                    {
                        "tool_name": tc.tool_name,
                        "tool_kwargs": tc.tool_kwargs,
                        "output": tc.output,
                    }
                    for tc in turn.tool_calls
                ],
                "sources": [
                    {
                        "file_name": src.file_name,
                        "score": src.score,
                        "text": src.text,
                    }
                    for src in turn.sources
                ],
            }

        sessions: dict[str, Any] = app.state.chat_sessions
        if session_id not in sessions:
            _evict_if_full(sessions)
            prior_turns = await _load_prior_turns()
            try:
                sessions[session_id] = await asyncio.to_thread(
                    rag.create_chat_engine,
                    active_cfg,
                    client=get_client(),
                    llm=app.state.llm,
                    embed_model=app.state.embed_model,
                    chat_history=prior_turns or None,
                )
            except RuntimeError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"Chat init failed: {exc}") from exc

        try:
            response = await asyncio.to_thread(sessions[session_id].chat, question)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Query failed: {exc}") from exc

        sources = [
            {
                "file_name": src.file_name,
                "score": src.score,
                "text": src.text,
            }
            for src in rag.extract_sources(response)
        ]
        return {
            "session_id": session_id,
            "mode": "rag",
            "answer": str(response).strip(),
            "tool_calls": [],
            "sources": sources,
        }

    @app.post("/api/chat/reset")
    async def api_chat_reset(payload: ResetChatRequest) -> dict[str, Any]:
        session_id = _validate_session_id(payload.session_id)
        engine = app.state.chat_sessions.pop(session_id, None)
        if engine is not None:
            engine.reset()
        agent_session = app.state.agent_sessions.pop(session_id, None)
        if agent_session is not None:
            agent_session.reset()
        return {"reset": True, "session_id": session_id}

    @app.post("/api/quiz/generate")
    async def api_quiz_generate(payload: QuizGenerateRequest) -> dict[str, Any]:
        active_cfg: rag.RagConfig = app.state.config
        source_file = (
            _safe_filename(payload.source_file) if payload.source_file else None
        )
        try:
            generated = await asyncio.to_thread(
                rag_quiz.generate_quiz,
                active_cfg,
                topic=payload.topic,
                num_questions=payload.num_questions,
                difficulty=payload.difficulty,
                source_file=source_file,
                client=get_client(),
                llm=app.state.llm,
                embed_model=app.state.embed_model,
            )
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"Quiz generation failed: {exc}"
            ) from exc

        app.state.quiz_store.save_quiz(generated)
        return generated.to_public_dict()

    @app.post("/api/quiz/submit")
    async def api_quiz_submit(payload: QuizSubmitRequest) -> dict[str, Any]:
        store: rag_quiz.QuizHistoryStore = app.state.quiz_store
        target_quiz = store.get_quiz(payload.quiz_id)
        if target_quiz is None:
            raise HTTPException(status_code=404, detail="Quiz session not found.")
        graded = rag_quiz.grade_quiz(
            target_quiz,
            payload.answers,
            duration_seconds=payload.duration_seconds,
        )
        store.record_attempt(graded["attempt"])
        return {
            "attempt": graded["attempt"],
            "question_results": graded["question_results"],
            "aggregate_stats": store.get_aggregate_stats(),
        }

    @app.get("/api/quiz/stats")
    async def api_quiz_stats() -> dict[str, Any]:
        store: rag_quiz.QuizHistoryStore = app.state.quiz_store
        return store.get_aggregate_stats()

    @app.delete("/api/quiz/stats")
    async def api_quiz_stats_reset() -> dict[str, Any]:
        store: rag_quiz.QuizHistoryStore = app.state.quiz_store
        store.clear_attempts()
        return store.get_aggregate_stats()

    @app.get("/api/threads")
    async def api_list_threads() -> dict[str, Any]:
        threads = await asyncio.to_thread(db_manager.list_threads)
        return {"threads": threads}

    @app.delete("/api/threads")
    async def api_clear_threads() -> dict[str, Any]:
        cleared = await asyncio.to_thread(db_manager.clear_threads)
        app.state.chat_sessions.clear()
        app.state.agent_sessions.clear()
        return {"cleared": cleared}

    @app.post("/api/threads")
    async def api_create_thread(payload: ThreadCreateRequest) -> dict[str, Any]:
        clean_id = (
            _validate_thread_id(payload.thread_id)
            if payload.thread_id
            else uuid.uuid4().hex
        )
        return await asyncio.to_thread(
            db_manager.initialize_thread,
            clean_id,
            title=payload.title,
            mode=payload.mode,
        )

    @app.get("/api/threads/{thread_id}")
    async def api_get_thread(thread_id: str) -> dict[str, Any]:
        clean_id = _validate_thread_id(thread_id)
        found = await asyncio.to_thread(db_manager.get_thread, clean_id)
        if found is None:
            raise HTTPException(status_code=404, detail="Thread not found.")
        return found

    @app.patch("/api/threads/{thread_id}")
    async def api_update_thread(
        thread_id: str, payload: ThreadUpdateRequest
    ) -> dict[str, Any]:
        clean_id = _validate_thread_id(thread_id)
        updated = await asyncio.to_thread(
            db_manager.update_thread,
            clean_id,
            title=payload.title,
            status=payload.status,
            mode=payload.mode,
        )
        if updated is None:
            raise HTTPException(status_code=404, detail="Thread not found.")
        return updated

    @app.delete("/api/threads/{thread_id}")
    async def api_delete_thread(thread_id: str) -> dict[str, Any]:
        clean_id = _validate_thread_id(thread_id)
        deleted = await asyncio.to_thread(db_manager.delete_thread, clean_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Thread not found.")
        app.state.chat_sessions.pop(clean_id, None)
        app.state.agent_sessions.pop(clean_id, None)
        return {"deleted": clean_id}

    @app.get("/api/threads/{thread_id}/messages")
    async def api_get_thread_messages(thread_id: str) -> dict[str, Any]:
        clean_id = _validate_thread_id(thread_id)
        return await asyncio.to_thread(db_manager.get_thread_messages, clean_id)

    @app.post("/api/threads/{thread_id}/messages")
    async def api_append_thread_message(
        thread_id: str, payload: ThreadMessageAppendRequest
    ) -> dict[str, Any]:
        clean_id = _validate_thread_id(thread_id)
        try:
            await asyncio.to_thread(
                db_manager.append_thread_message,
                clean_id,
                {"parentId": payload.parentId, "message": payload.message},
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"saved": True, "thread_id": clean_id}

    if use_next_export and (WEB_OUT_DIR / "_next").is_dir():
        app.mount(
            "/_next",
            StaticFiles(directory=str(WEB_OUT_DIR / "_next")),
            name="next_assets",
        )

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    return app


app = create_app()


if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host=host, port=port)
