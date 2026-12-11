"""Offline FastAPI backend and static frontend tests for qdrant_rag."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.llms import MockLLM

import app as web_app
import rag


@pytest.fixture()
def api_client(tmp_path: Path):
    data_dir = tmp_path / "data"
    qdrant_dir = tmp_path / "qdrant_storage"
    data_dir.mkdir(parents=True)
    (data_dir / "notes.md").write_text(
        "# External Storage\nQdrant stores embeddings outside the app.",
        encoding="utf-8",
    )

    cfg = rag.RagConfig(
        data_dir=data_dir,
        qdrant_local_path=qdrant_dir,
        qdrant_collection="web_test_docs",
        top_k=2,
    )
    qdrant = rag.create_qdrant_client(cfg)
    fastapi_app = web_app.create_app(
        cfg,
        client=qdrant,
        llm=MockLLM(max_tokens=32),
        embed_model=MockEmbedding(embed_dim=8),
    )
    try:
        with TestClient(fastapi_app) as client:
            yield client, data_dir
    finally:
        qdrant.close()


def test_serves_frontend_and_security_headers(api_client) -> None:
    client, _ = api_client
    home = client.get("/")
    assert home.status_code == 200
    assert "Qdrant RAG" in home.text
    assert "Content-Security-Policy" in home.headers
    assert home.headers["X-Content-Type-Options"] == "nosniff"
    assert home.headers["X-Frame-Options"] == "DENY"

    js = client.get("/static/app.js")
    assert js.status_code == 200
    assert "refreshStatus" in js.text


def test_status_upload_ingest_chat_and_delete_flow(api_client) -> None:
    client, data_dir = api_client

    # Status before ingest
    status_before = client.get("/api/status")
    assert status_before.status_code == 200
    assert status_before.json()["collection_exists"] is False
    assert status_before.json()["files_count"] == 1

    # Chat before ingest returns clear 400 error
    early_chat = client.post("/api/chat", json={"message": "What is Qdrant?"})
    assert early_chat.status_code == 400

    # Upload a new valid file
    upload = client.post(
        "/api/upload",
        files=[("files", ("faq.txt", b"Qdrant is an external vector database.", "text/plain"))],
    )
    assert upload.status_code == 200
    assert upload.json()["uploaded"][0]["name"] == "faq.txt"
    assert (data_dir / "faq.txt").is_file()

    # Reject unsupported extension & hidden dotfile
    bad_ext = client.post(
        "/api/upload",
        files=[("files", ("script.exe", b"nope", "application/octet-stream"))],
    )
    assert bad_ext.status_code == 400

    bad_hidden = client.post(
        "/api/upload",
        files=[("files", (".env", b"SECRET=1", "text/plain"))],
    )
    assert bad_hidden.status_code == 400

    # Ingest into Qdrant
    ingest_res = client.post("/api/ingest", json={"rebuild": False})
    assert ingest_res.status_code == 200
    assert ingest_res.json()["files_loaded"] == 2
    assert ingest_res.json()["points_count"] >= 2

    # Multi-turn chat against Qdrant
    chat1 = client.post("/api/chat", json={"message": "Where are embeddings stored?"})
    assert chat1.status_code == 200
    payload1 = chat1.json()
    assert payload1["session_id"]
    assert isinstance(payload1["answer"], str)
    assert len(payload1["sources"]) >= 1

    chat2 = client.post(
        "/api/chat",
        json={"message": "Tell me more", "session_id": payload1["session_id"]},
    )
    assert chat2.status_code == 200
    assert chat2.json()["session_id"] == payload1["session_id"]

    # Reset chat session
    reset_res = client.post(
        "/api/chat/reset",
        json={"session_id": payload1["session_id"]},
    )
    assert reset_res.status_code == 200
    assert reset_res.json()["reset"] is True

    # Delete uploaded file & rebuild collection
    del_res = client.delete("/api/files/faq.txt")
    assert del_res.status_code == 200
    assert not (data_dir / "faq.txt").exists()

    rebuild_res = client.post("/api/ingest", json={"rebuild": True})
    assert rebuild_res.status_code == 200
    assert rebuild_res.json()["files_loaded"] == 1


def test_agent_mode_endpoint_returns_tool_traces(tmp_path: Path) -> None:
    from llama_index.core.llms.function_calling import ToolSelection
    from qdrant_client import QdrantClient

    from test_agent import ScriptedFunctionLLM

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "notes.md").write_text("Qdrant external vector storage.", encoding="utf-8")

    cfg = rag.RagConfig(
        data_dir=data_dir,
        qdrant_collection="web_agent_test",
        top_k=2,
    )
    scripted_llm = ScriptedFunctionLLM(
        steps=[
            (
                "",
                [ToolSelection(tool_id="w1", tool_name="list_documents", tool_kwargs={})],
            ),
            ("You have 1 file: notes.md.", []),
        ]
    )
    mem_client = QdrantClient(":memory:")
    fastapi_app = web_app.create_app(
        cfg,
        client=mem_client,
        llm=scripted_llm,
        embed_model=MockEmbedding(embed_dim=8),
    )
    try:
        with TestClient(fastapi_app) as client:
            res = client.post(
                "/api/chat",
                json={"message": "List my files", "mode": "agent"},
            )
            assert res.status_code == 200
            body = res.json()
            assert body["mode"] == "agent"
            assert body["answer"] == "You have 1 file: notes.md."
            assert body["tool_calls"][0]["tool_name"] == "list_documents"
    finally:
        mem_client.close()
