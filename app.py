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
import rag

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_FILES_PER_UPLOAD = 10
MAX_SESSIONS = 50
SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")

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


class IngestRequest(BaseModel):
    rebuild: bool = False


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    session_id: str | None = None
    mode: Literal["rag", "agent"] = "rag"


class ResetChatRequest(BaseModel):
    session_id: str = Field(..., min_length=8, max_length=64)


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
) -> FastAPI:
    """Create the FastAPI application with optional injected dependencies for testing."""
    cfg = config or load_runtime_config()
    owns_client = client is None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if client is not None:
            app.state.qdrant_client = client
        try:
            yield
        finally:
            if owns_client and getattr(app.state, "qdrant_client", None) is not None:
                app.state.qdrant_client.close()

    app = FastAPI(title="Qdrant Cloud LlamaIndex RAG + Agent", lifespan=lifespan)
    app.state.config = cfg
    app.state.qdrant_client = client
    app.state.llm = llm
    app.state.embed_model = embed_model
    app.state.chat_sessions: dict[str, Any] = {}
    app.state.agent_sessions: dict[str, rag_agent.RagAgentSession] = {}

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
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type"],
    )

    def get_client() -> QdrantClient:
        if app.state.qdrant_client is None:
            app.state.qdrant_client = rag.create_qdrant_client(app.state.config)
        return app.state.qdrant_client

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = CSP_HEADER
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    @app.get("/")
    async def index_page() -> FileResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.is_file():
            raise HTTPException(status_code=404, detail="Frontend assets not found.")
        return FileResponse(index_file)

    @app.get("/api/status")
    async def api_status() -> dict[str, Any]:
        active_cfg: rag.RagConfig = app.state.config
        try:
            summary = await asyncio.to_thread(rag.get_status, active_cfg, client=get_client())
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Qdrant error: {exc}") from exc
        files = _list_data_files(active_cfg.data_dir)
        return {
            "target": summary.target,
            "collection_name": summary.collection_name,
            "collection_exists": summary.collection_exists,
            "points_count": summary.points_count,
            "llm_model": active_cfg.gemini_model,
            "embed_model": active_cfg.gemini_embed_model,
            "files_count": len(files),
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
        return {"deleted": safe_name}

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
        }

    @app.post("/api/chat")
    async def api_chat(payload: ChatRequest) -> dict[str, Any]:
        question = payload.message.strip()
        if not question:
            raise HTTPException(status_code=400, detail="Message must not be empty.")

        session_id = _validate_session_id(payload.session_id)
        active_cfg: rag.RagConfig = app.state.config

        if payload.mode == "agent":
            agent_sessions: dict[str, rag_agent.RagAgentSession] = (
                app.state.agent_sessions
            )
            if session_id not in agent_sessions:
                _evict_if_full(agent_sessions)
                agent_sessions[session_id] = rag_agent.RagAgentSession(
                    active_cfg,
                    client=get_client(),
                    llm=app.state.llm,
                    embed_model=app.state.embed_model,
                )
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
            try:
                sessions[session_id] = await asyncio.to_thread(
                    rag.create_chat_engine,
                    active_cfg,
                    client=get_client(),
                    llm=app.state.llm,
                    embed_model=app.state.embed_model,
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

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    return app


app = create_app()


if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host=host, port=port)
