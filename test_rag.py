"""Offline end-to-end tests for the Qdrant-backed LlamaIndex RAG system."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.llms import MockLLM

import rag


@pytest.fixture()
def sample_env(tmp_path: Path) -> tuple[Path, Path]:
    data_dir = tmp_path / "data"
    qdrant_dir = tmp_path / "qdrant_storage"
    data_dir.mkdir(parents=True)

    (data_dir / "policy.txt").write_text(
        "Employees may expense up to 50 dollars per month for home internet.",
        encoding="utf-8",
    )
    (data_dir / "architecture.md").write_text(
        "# Vector Storage\nEmbeddings are stored externally in Qdrant.",
        encoding="utf-8",
    )
    (data_dir / ".hidden.md").write_text("Ignore hidden files.", encoding="utf-8")
    (data_dir / "ignored.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    return data_dir, qdrant_dir


def test_discover_files_filters_supported_and_hidden(
    sample_env: tuple[Path, Path],
) -> None:
    data_dir, _ = sample_env
    files = rag.discover_files(data_dir)
    assert [f.name for f in files] == ["architecture.md", "policy.txt"]


def test_ingest_persist_and_query_from_qdrant(
    sample_env: tuple[Path, Path],
) -> None:
    data_dir, qdrant_dir = sample_env
    cfg = rag.RagConfig(
        data_dir=data_dir,
        qdrant_local_path=qdrant_dir,
        qdrant_collection="test_docs",
        top_k=2,
    )
    llm = MockLLM(max_tokens=32)
    embed = MockEmbedding(embed_dim=8)

    status_before = rag.get_status(cfg)
    assert status_before.collection_exists is False
    assert status_before.points_count == 0

    summary = rag.ingest(cfg, llm=llm, embed_model=embed)
    assert summary.files_loaded == 2
    assert summary.documents_loaded == 2
    assert summary.collection_name == "test_docs"
    assert summary.points_count >= 2

    status_after = rag.get_status(cfg)
    assert status_after.collection_exists is True
    assert status_after.points_count == summary.points_count

    # Query opens a fresh QdrantClient against persisted external storage without re-ingesting
    result = rag.ask(
        cfg,
        "Where are embeddings stored?",
        llm=llm,
        embed_model=embed,
    )
    assert isinstance(result.answer, str)
    assert len(result.sources) >= 1
    assert {s.file_name for s in result.sources} <= {"architecture.md", "policy.txt"}


def test_ingest_rebuild_replaces_collection(
    sample_env: tuple[Path, Path],
) -> None:
    data_dir, qdrant_dir = sample_env
    cfg = rag.RagConfig(
        data_dir=data_dir,
        qdrant_local_path=qdrant_dir,
        qdrant_collection="rebuild_docs",
    )
    llm = MockLLM(max_tokens=16)
    embed = MockEmbedding(embed_dim=8)

    first = rag.ingest(cfg, llm=llm, embed_model=embed)
    assert first.points_count >= 2

    # Remove one file and rebuild: collection count should shrink
    (data_dir / "policy.txt").unlink()
    rebuilt = rag.ingest(cfg, rebuild=True, llm=llm, embed_model=embed)
    assert rebuilt.files_loaded == 1
    assert rebuilt.points_count < first.points_count


def test_query_before_ingest_raises_clear_error(tmp_path: Path) -> None:
    cfg = rag.RagConfig(
        data_dir=tmp_path,
        qdrant_local_path=tmp_path / "empty_qdrant",
        qdrant_collection="missing_collection",
    )
    with pytest.raises(RuntimeError, match="does not exist yet"):
        rag.ask(
            cfg,
            "Hello?",
            llm=MockLLM(max_tokens=16),
            embed_model=MockEmbedding(embed_dim=8),
        )


def test_create_qdrant_client_cloud_and_missing_config() -> None:
    unconfigured = rag.RagConfig()
    with pytest.raises(ValueError, match="QDRANT_URL"):
        rag.create_qdrant_client(unconfigured)

    cloud_cfg = rag.RagConfig(
        qdrant_url="https://example.aws.cloud.qdrant.io:6333",
        qdrant_api_key="secret-key",
    )
    with patch("rag.QdrantClient") as mock_client:
        rag.create_qdrant_client(cloud_cfg)
        mock_client.assert_called_once_with(
            url="https://example.aws.cloud.qdrant.io:6333",
            api_key="secret-key",
            timeout=30,
        )
