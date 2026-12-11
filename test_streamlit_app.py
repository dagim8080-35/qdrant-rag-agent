"""Offline tests for the Streamlit frontend (streamlit_app.py)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.llms import MockLLM
from qdrant_client import QdrantClient
from streamlit.testing.v1 import AppTest

import rag
import streamlit_app


def test_load_runtime_config_resolves_paths() -> None:
    cfg = streamlit_app.load_runtime_config()
    assert cfg.data_dir.is_absolute()
    assert cfg.data_dir.parent == streamlit_app.APP_DIR


def test_save_uploaded_file_validation(tmp_path: Path) -> None:
    saved = streamlit_app.save_uploaded_file(tmp_path, "../notes.md", b"# Hello")
    assert saved == (tmp_path / "notes.md").resolve()
    assert saved.read_bytes() == b"# Hello"

    assert [p.name for p in streamlit_app.list_data_files(tmp_path)] == ["notes.md"]
    assert streamlit_app.list_data_files(tmp_path / "missing") == []

    with pytest.raises(ValueError, match="Unsupported file type"):
        streamlit_app.save_uploaded_file(tmp_path, "bad.exe", b"123")

    with pytest.raises(ValueError, match="Invalid filename"):
        streamlit_app.save_uploaded_file(tmp_path, ".env", b"SECRET=1")

    with pytest.raises(ValueError, match="10 MB"):
        streamlit_app.save_uploaded_file(
            tmp_path, "huge.txt", b"a" * (streamlit_app.MAX_UPLOAD_BYTES + 1)
        )


def test_run_chat_turn_against_qdrant(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "guide.md").write_text(
        "Streamlit provides the interactive chat frontend for Qdrant.",
        encoding="utf-8",
    )

    cfg = rag.RagConfig(
        data_dir=data_dir,
        qdrant_local_path=tmp_path / "qdrant",
        qdrant_collection="st_test_docs",
        top_k=2,
    )
    llm = MockLLM(max_tokens=32)
    embed = MockEmbedding(embed_dim=8)
    client = rag.create_qdrant_client(cfg)
    try:
        rag.ingest(cfg, client=client, llm=llm, embed_model=embed)
        fake_state: dict = {}
        with patch.object(streamlit_app.st, "session_state", fake_state):
            reply = streamlit_app.run_chat_turn(
                cfg,
                "What provides the frontend?",
                client=client,
                llm=llm,
                embed_model=embed,
            )
        assert reply["role"] == "assistant"
        assert isinstance(reply["content"], str)
        assert len(reply["sources"]) >= 1
        assert reply["sources"][0]["file_name"] == "guide.md"
    finally:
        client.close()


def test_streamlit_apptest_renders_cleanly(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "doc.txt").write_text("Qdrant external vector store.", encoding="utf-8")

    cfg = rag.RagConfig(
        data_dir=data_dir,
        qdrant_collection="st_render_docs",
    )
    mem_client = QdrantClient(":memory:")
    try:
        with (
            patch("streamlit_app.load_runtime_config", return_value=cfg),
            patch("streamlit_app.get_client", return_value=mem_client),
        ):
            at = AppTest.from_file(str(Path(__file__).with_name("streamlit_app.py")))
            at.run(timeout=15)
            assert not at.exception
            assert any("Knowledge Base Agent" in h.value for h in at.header)
    finally:
        mem_client.close()


def test_run_agent_turn_helper(tmp_path: Path) -> None:
    cfg = rag.RagConfig(data_dir=tmp_path, qdrant_collection="st_agent")
    mem_client = QdrantClient(":memory:")
    fake_turn = streamlit_app.rag_agent.AgentTurnResult(
        answer="Agent reply.",
        tool_calls=(
            streamlit_app.rag_agent.ToolTrace(
                tool_name="get_storage_status",
                tool_kwargs={},
                output="Exists: False",
            ),
        ),
        sources=(),
    )
    fake_state: dict = {}
    try:
        with (
            patch.object(streamlit_app.st, "session_state", fake_state),
            patch.object(streamlit_app.rag_agent, "RagAgentSession") as mock_session_cls,
        ):
            mock_session_cls.return_value.run_turn_sync.return_value = fake_turn
            reply = streamlit_app.run_agent_turn(cfg, "Check status", client=mem_client)
        assert reply["content"] == "Agent reply."
        assert reply["tool_calls"][0]["tool_name"] == "get_storage_status"
    finally:
        mem_client.close()
