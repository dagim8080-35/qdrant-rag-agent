"""Simple LlamaIndex RAG system backed by Qdrant Cloud (or local Qdrant) external storage."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from dotenv import load_dotenv
from google.genai import types as genai_types
from llama_index.core import (
    Settings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
)
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.llms.llm import LLM
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models

SUPPORTED_EXTENSIONS: tuple[str, ...] = (".pdf", ".txt", ".md", ".markdown", ".docx")
DEFAULT_SYSTEM_PROMPT = (
    "You are Canova, the ASTU Study Companion assistant. Answer student questions strictly "
    "from the retrieved course notes, cite the lecture filename and page in the format "
    "[<file_name>, p. <page>] whenever information is present, and reply with "
    "\"not in your notes\" followed by a helpful pointer to related course topics or "
    "where to check next when the answer is missing from the retrieved context."
)


@dataclass(frozen=True)
class RagConfig:
    """Configuration for Gemini models, Qdrant external storage, and retrieval."""

    gemini_api_key: str = ""
    gemini_model: str = "gemini-4-hydrogen"
    gemini_embed_model: str = "gemini-embedding-2"
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_collection: str = "rag_documents"
    qdrant_local_path: Path | None = None
    qdrant_timeout: int = 30
    database_url: str = ""
    data_dir: Path = Path("./data")
    chunk_size: int = 512
    chunk_overlap: int = 64
    top_k: int = 4
    temperature: float = 0.1

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> RagConfig:
        """Load configuration from a .env file and environment variables."""
        target_env = env_file if env_file is not None else Path(__file__).with_name(".env")
        if target_env.is_file():
            load_dotenv(dotenv_path=target_env, override=False)
        else:
            load_dotenv(override=False)

        local_raw = os.getenv("QDRANT_LOCAL_PATH", "").strip()
        return cls(
            gemini_api_key=(
                os.getenv("GEMINI_API_KEY", "").strip()
                or os.getenv("GOOGLE_API_KEY", "").strip()
            ),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-4-hydrogen").strip()
            or "gemini-4-hydrogen",
            gemini_embed_model=os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-2").strip()
            or "gemini-embedding-2",
            qdrant_url=os.getenv("QDRANT_URL", "").strip(),
            qdrant_api_key=os.getenv("QDRANT_API_KEY", "").strip(),
            qdrant_collection=os.getenv("QDRANT_COLLECTION", "rag_documents").strip()
            or "rag_documents",
            qdrant_local_path=Path(local_raw) if local_raw else None,
            qdrant_timeout=max(5, int(os.getenv("QDRANT_TIMEOUT", "30"))),
            database_url=os.getenv("DATABASE_URL", "").strip(),
            data_dir=Path(os.getenv("DATA_DIR", "./data")),
            chunk_size=max(64, int(os.getenv("CHUNK_SIZE", "512"))),
            chunk_overlap=max(0, int(os.getenv("CHUNK_OVERLAP", "64"))),
            top_k=max(1, int(os.getenv("TOP_K", "4"))),
            temperature=float(os.getenv("TEMPERATURE", "0.1")),
        )


@dataclass(frozen=True)
class SourceSnippet:
    """Retrieved source reference returned alongside a RAG answer."""

    file_name: str
    score: float | None
    text: str
    page_label: str | None = None


@dataclass(frozen=True)
class IngestSummary:
    """Summary of an ingestion run into Qdrant."""

    files_loaded: int
    documents_loaded: int
    collection_name: str
    points_count: int
    new_files: int = 0
    updated_files: int = 0
    skipped_files: int = 0
    removed_files: int = 0


@dataclass(frozen=True)
class QueryResult:
    """Answer and retrieved source snippets for a RAG query."""

    answer: str
    sources: tuple[SourceSnippet, ...]


@dataclass(frozen=True)
class StatusSummary:
    """Status of the configured Qdrant storage backend and collection."""

    target: str
    collection_name: str
    collection_exists: bool
    points_count: int


def create_qdrant_client(config: RagConfig) -> QdrantClient:
    """Create a QdrantClient for Qdrant Cloud (or local disk when configured)."""
    if config.qdrant_url:
        return QdrantClient(
            url=config.qdrant_url,
            api_key=config.qdrant_api_key or None,
            timeout=config.qdrant_timeout,
        )
    if config.qdrant_local_path is not None:
        config.qdrant_local_path.mkdir(parents=True, exist_ok=True)
        return QdrantClient(path=str(config.qdrant_local_path))
    raise ValueError(
        "Qdrant storage is not configured. Set QDRANT_URL and QDRANT_API_KEY in .env "
        "for Qdrant Cloud, or set QDRANT_LOCAL_PATH for local disk storage."
    )


@contextmanager
def _resolve_client(
    config: RagConfig, client: QdrantClient | None
) -> Iterator[QdrantClient]:
    if client is not None:
        yield client
        return
    created = create_qdrant_client(config)
    try:
        yield created
    finally:
        created.close()


def validate_data_filename(raw_name: str) -> str:
    """Validate and normalize a document filename within data_dir."""
    name = Path(raw_name).name.strip()
    if not name or name in {".", ".."} or name.startswith("."):
        raise ValueError(f"Invalid filename: {raw_name!r}")
    if any(ch in name for ch in ("/", "\\", "\x00")):
        raise ValueError(f"Invalid filename: {raw_name!r}")
    if Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(SUPPORTED_EXTENSIONS)
        raise ValueError(f"Unsupported file type for {name!r}. Allowed: {allowed}")
    return name


class SyncBackedGoogleGenAI(GoogleGenAI):
    """GoogleGenAI variant that routes async calls through sync httpx to avoid Windows aiohttp hangs."""

    async def _achat(self, messages: Any, **kwargs: Any):
        return await asyncio.to_thread(self._chat, messages, **kwargs)

    async def acomplete(self, prompt: str, formatted: bool = False, **kwargs: Any):
        return await asyncio.to_thread(self.complete, prompt, formatted=formatted, **kwargs)


def configure_models(
    config: RagConfig,
    *,
    llm: LLM | None = None,
    embed_model: BaseEmbedding | None = None,
    system_prompt: str | None = DEFAULT_SYSTEM_PROMPT,
) -> tuple[LLM, BaseEmbedding]:
    """Register Gemini (or injected test) LLM and embedding models on LlamaIndex Settings."""
    if llm is None or embed_model is None:
        if not config.gemini_api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set. Add GEMINI_API_KEY to your .env file or environment."
            )

    gen_config = (
        genai_types.GenerateContentConfig(system_instruction=system_prompt)
        if system_prompt
        else None
    )
    resolved_llm = llm or SyncBackedGoogleGenAI(
        model=config.gemini_model,
        api_key=config.gemini_api_key,
        temperature=config.temperature,
        max_tokens=65536,
        context_window=1_048_576,
        generation_config=gen_config,
    )
    resolved_embed = embed_model or GoogleGenAIEmbedding(
        model_name=config.gemini_embed_model,
        api_key=config.gemini_api_key,
    )
    Settings.llm = resolved_llm
    Settings.embed_model = resolved_embed
    return resolved_llm, resolved_embed


def discover_files(data_dir: Path) -> list[Path]:
    """Return sorted supported document paths inside data_dir."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory does not exist: {data_dir}")
    if not data_dir.is_dir():
        raise NotADirectoryError(f"Data path is not a directory: {data_dir}")

    exts = {ext.lower() for ext in SUPPORTED_EXTENSIONS}
    files = sorted(
        path
        for path in data_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in exts
        and not any(part.startswith(".") for part in path.relative_to(data_dir).parts)
    )
    if not files:
        raise ValueError(
            f"No supported documents ({', '.join(SUPPORTED_EXTENSIONS)}) found in {data_dir}."
        )
    return files


def _delete_collection(qdrant: QdrantClient, collection_name: str) -> None:
    """Delete a Qdrant collection, closing local SQLite handles first on Windows."""
    inner = getattr(qdrant, "_client", None)
    collections = getattr(inner, "collections", None)
    if isinstance(collections, dict):
        local_col = collections.get(collection_name)
        if local_col is not None and hasattr(local_col, "close"):
            local_col.close()
    qdrant.delete_collection(collection_name)


def _file_sha256(path: Path) -> str:
    """Compute a streaming SHA-256 hex digest for deduplicating indexed files."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _scan_indexed_files(
    qdrant: QdrantClient, collection_name: str
) -> dict[str, dict[str, Any]]:
    """Map indexed filenames/relative paths in Qdrant to their hashes and point IDs."""
    indexed: dict[str, dict[str, Any]] = {}
    offset: Any = None
    while True:
        points, next_offset = qdrant.scroll(
            collection_name=collection_name,
            limit=256,
            offset=offset,
            with_payload=["file_name", "file_hash", "rel_path"],
            with_vectors=False,
        )
        for point in points:
            payload = point.payload or {}
            key = str(payload.get("rel_path") or payload.get("file_name") or "").strip()
            if not key:
                continue
            entry = indexed.setdefault(key, {"hashes": set(), "point_ids": []})
            raw_hash = payload.get("file_hash")
            entry["hashes"].add(str(raw_hash) if raw_hash else None)
            entry["point_ids"].append(point.id)
        if next_offset is None:
            break
        offset = next_offset
    return indexed


def _delete_qdrant_points(
    qdrant: QdrantClient, collection_name: str, point_ids: list[Any]
) -> None:
    """Remove stale or modified document vectors from Qdrant in safe batches."""
    for start in range(0, len(point_ids), 500):
        batch = point_ids[start : start + 500]
        qdrant.delete(
            collection_name=collection_name,
            points_selector=models.PointIdsList(points=batch),
            wait=True,
        )


def remove_file_vectors(
    config: RagConfig,
    filename: str,
    *,
    client: QdrantClient | None = None,
) -> int:
    """Delete any vectors in Qdrant belonging to a removed file."""
    target_rel = filename.replace("\\", "/").strip()
    target_name = Path(target_rel).name.lower()
    if not target_name:
        return 0

    with _resolve_client(config, client) as qdrant:
        if not qdrant.collection_exists(config.qdrant_collection):
            return 0
        indexed = _scan_indexed_files(qdrant, config.qdrant_collection)
        point_ids: list[Any] = []
        for key, entry in indexed.items():
            norm_key = key.replace("\\", "/").strip()
            if norm_key == target_rel or Path(norm_key).name.lower() == target_name:
                point_ids.extend(entry["point_ids"])
        if point_ids:
            _delete_qdrant_points(qdrant, config.qdrant_collection, point_ids)
        return len(point_ids)


def _load_tagged_documents(
    pending_files: list[tuple[str, Path, str]],
) -> list[Any]:
    """Load documents for pending files and attach file_hash + rel_path metadata."""
    documents: list[Any] = []
    for rel_key, path, file_hash in pending_files:
        loaded = SimpleDirectoryReader(
            input_files=[str(path)],
            filename_as_id=True,
        ).load_data()
        for doc in loaded:
            doc.metadata["file_hash"] = file_hash
            doc.metadata["rel_path"] = rel_key
        documents.extend(loaded)
    return documents


def ingest(
    config: RagConfig,
    *,
    rebuild: bool = False,
    client: QdrantClient | None = None,
    llm: LLM | None = None,
    embed_model: BaseEmbedding | None = None,
) -> IngestSummary:
    """Load local documents, skip unchanged files, and upsert changes into Qdrant."""
    configure_models(config, llm=llm, embed_model=embed_model)
    files = discover_files(config.data_dir)
    current_entries = [
        (
            str(path.relative_to(config.data_dir)).replace("\\", "/"),
            path,
            _file_sha256(path),
        )
        for path in files
    ]

    splitter = SentenceSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
    )

    files_to_ingest: list[tuple[str, Path, str]] = []
    stale_point_ids: list[Any] = []
    new_files = 0
    updated_files = 0
    skipped_files = 0
    removed_files = 0

    with _resolve_client(config, client) as qdrant:
        exists = qdrant.collection_exists(config.qdrant_collection)
        if rebuild and exists:
            _delete_collection(qdrant, config.qdrant_collection)
            exists = False

        if not exists:
            files_to_ingest = current_entries
            new_files = len(current_entries)
        else:
            indexed = _scan_indexed_files(qdrant, config.qdrant_collection)
            matched_keys: set[str] = set()
            for rel_key, path, file_hash in current_entries:
                key_used = rel_key
                entry = indexed.get(rel_key)
                if entry is None and rel_key != path.name:
                    candidate = indexed.get(path.name)
                    if candidate is not None and None in candidate["hashes"]:
                        entry = candidate
                        key_used = path.name

                if entry is None:
                    files_to_ingest.append((rel_key, path, file_hash))
                    new_files += 1
                    continue

                matched_keys.add(key_used)
                hashes = entry["hashes"]
                if hashes == {file_hash} or hashes == {None}:
                    skipped_files += 1
                    continue

                stale_point_ids.extend(entry["point_ids"])
                files_to_ingest.append((rel_key, path, file_hash))
                updated_files += 1

            for key, entry in indexed.items():
                if key not in matched_keys:
                    stale_point_ids.extend(entry["point_ids"])
                    removed_files += 1

            if stale_point_ids:
                _delete_qdrant_points(
                    qdrant, config.qdrant_collection, stale_point_ids
                )

        documents: list[Any] = []
        if files_to_ingest:
            documents = _load_tagged_documents(files_to_ingest)
            vector_store = QdrantVectorStore(
                client=qdrant,
                collection_name=config.qdrant_collection,
            )
            storage_context = StorageContext.from_defaults(vector_store=vector_store)
            VectorStoreIndex.from_documents(
                documents,
                storage_context=storage_context,
                transformations=[splitter],
                show_progress=True,
            )

        info = qdrant.get_collection(config.qdrant_collection)
        points_count = int(info.points_count or 0)

    return IngestSummary(
        files_loaded=len(files_to_ingest),
        documents_loaded=len(documents),
        collection_name=config.qdrant_collection,
        points_count=points_count,
        new_files=new_files,
        updated_files=updated_files,
        skipped_files=skipped_files,
        removed_files=removed_files,
    )


def load_index(
    config: RagConfig,
    *,
    client: QdrantClient,
    llm: LLM | None = None,
    embed_model: BaseEmbedding | None = None,
) -> VectorStoreIndex:
    """Connect to an existing Qdrant collection as a LlamaIndex VectorStoreIndex."""
    configure_models(config, llm=llm, embed_model=embed_model)
    if not client.collection_exists(config.qdrant_collection):
        raise RuntimeError(
            f"Qdrant collection '{config.qdrant_collection}' does not exist yet. "
            "Run `python rag.py ingest` first."
        )
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=config.qdrant_collection,
    )
    return VectorStoreIndex.from_vector_store(vector_store=vector_store)


def extract_sources(response: object) -> tuple[SourceSnippet, ...]:
    """Extract normalized source snippets from a LlamaIndex query or chat response."""
    return tuple(
        SourceSnippet(
            file_name=str(
                node_with_score.node.metadata.get("file_name")
                or node_with_score.node.metadata.get("file_path")
                or "unknown"
            ),
            score=node_with_score.score,
            text=node_with_score.node.get_content().strip(),
            page_label=(
                str(node_with_score.node.metadata["page_label"])
                if node_with_score.node.metadata.get("page_label") is not None
                else None
            ),
        )
        for node_with_score in getattr(response, "source_nodes", [])
    )


def build_chat_history(turns: list[tuple[str, str]]) -> list[ChatMessage]:
    """Convert (role, text) pairs into LlamaIndex ChatMessage history objects."""
    history: list[ChatMessage] = []
    for role, content in turns:
        msg_role = MessageRole.USER if role == "user" else MessageRole.ASSISTANT
        history.append(ChatMessage(role=msg_role, content=content))
    return history


def create_chat_engine(
    config: RagConfig,
    *,
    client: QdrantClient,
    llm: LLM | None = None,
    embed_model: BaseEmbedding | None = None,
    chat_history: list[tuple[str, str]] | None = None,
):
    """Build a multi-turn condense+context chat engine backed by Qdrant."""
    index = load_index(config, client=client, llm=llm, embed_model=embed_model)
    kwargs: dict[str, Any] = {
        "chat_mode": "condense_plus_context",
        "similarity_top_k": config.top_k,
    }
    if chat_history:
        kwargs["chat_history"] = build_chat_history(chat_history)
    return index.as_chat_engine(**kwargs)


def ask(
    config: RagConfig,
    question: str,
    *,
    client: QdrantClient | None = None,
    llm: LLM | None = None,
    embed_model: BaseEmbedding | None = None,
) -> QueryResult:
    """Run a single-turn RAG query against Qdrant external storage."""
    clean_question = question.strip()
    if not clean_question:
        raise ValueError("Question must not be empty.")

    with _resolve_client(config, client) as qdrant:
        index = load_index(config, client=qdrant, llm=llm, embed_model=embed_model)
        query_engine = index.as_query_engine(similarity_top_k=config.top_k)
        response = query_engine.query(clean_question)

    return QueryResult(
        answer=str(response).strip(),
        sources=extract_sources(response),
    )


def get_status(
    config: RagConfig,
    *,
    client: QdrantClient | None = None,
) -> StatusSummary:
    """Inspect the configured Qdrant storage backend and collection."""
    target = config.qdrant_url or str(config.qdrant_local_path or "unconfigured")
    with _resolve_client(config, client) as qdrant:
        exists = qdrant.collection_exists(config.qdrant_collection)
        points = 0
        if exists:
            info = qdrant.get_collection(config.qdrant_collection)
            points = int(info.points_count or 0)
    return StatusSummary(
        target=target,
        collection_name=config.qdrant_collection,
        collection_exists=exists,
        points_count=points,
    )


def run_chat(config: RagConfig) -> None:
    """Interactive multi-turn terminal chat backed by Qdrant external storage."""
    with _resolve_client(config, None) as qdrant:
        index = load_index(config, client=qdrant)
        chat_engine = index.as_chat_engine(
            chat_mode="condense_plus_context",
            similarity_top_k=config.top_k,
        )
        print(
            f"Connected to Qdrant collection '{config.qdrant_collection}'. "
            "Type /reset to clear history, or 'exit' to quit.\n"
        )
        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nBye!")
                break
            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit"}:
                print("Bye!")
                break
            if user_input == "/reset":
                chat_engine.reset()
                print("Chat history cleared.\n")
                continue

            response = chat_engine.chat(user_input)
            print(f"\nAssistant: {str(response).strip()}\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Simple LlamaIndex RAG CLI backed by Qdrant external storage."
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional path to a .env file (defaults to ./qdrant_rag/.env).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="Check Qdrant connection and collection count.")

    ingest_cmd = sub.add_parser("ingest", help="Ingest documents into Qdrant.")
    ingest_cmd.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Override DATA_DIR for ingestion.",
    )
    ingest_cmd.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete and recreate the Qdrant collection before ingesting.",
    )

    query_cmd = sub.add_parser("query", help="Ask a single question.")
    query_cmd.add_argument("question", help="Natural-language question to ask.")

    sub.add_parser("chat", help="Start an interactive multi-turn chat.")

    agent_cmd = sub.add_parser(
        "agent",
        help="Run the integrating FunctionAgent (one-shot with prompt, or interactive without).",
    )
    agent_cmd.add_argument(
        "prompt",
        nargs="?",
        default=None,
        help="Optional one-shot task or question for the agent.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = RagConfig.from_env(args.env_file)

    if args.command == "status":
        summary = get_status(config)
        print(f"Qdrant target : {summary.target}")
        print(f"Collection    : {summary.collection_name}")
        print(f"Exists        : {summary.collection_exists}")
        print(f"Stored vectors: {summary.points_count}")
        return 0

    if args.command == "ingest":
        if args.data_dir is not None:
            config = RagConfig(
                **{**config.__dict__, "data_dir": args.data_dir}
            )
        summary = ingest(config, rebuild=args.rebuild)
        print(
            f"Ingested {summary.files_loaded} file(s) ({summary.documents_loaded} document(s)) "
            f"into Qdrant collection '{summary.collection_name}' "
            f"({summary.points_count} vectors stored)."
        )
        return 0

    if args.command == "query":
        result = ask(config, args.question)
        print(f"\nAnswer:\n{result.answer}\n")
        if result.sources:
            print("Sources:")
            for idx, src in enumerate(result.sources, start=1):
                score_str = f"{src.score:.4f}" if src.score is not None else "n/a"
                preview = " ".join(src.text.split())[:140]
                print(f"  [{idx}] {src.file_name} (score={score_str}): {preview}...")
        return 0

    if args.command == "chat":
        run_chat(config)
        return 0

    if args.command == "agent":
        import agent as rag_agent

        session = rag_agent.RagAgentSession(config)
        try:
            if args.prompt:
                _print_agent_turn(session.run_turn_sync(args.prompt))
                return 0

            print(
                f"Agent connected to Qdrant collection '{config.qdrant_collection}'. "
                "Type /reset to clear history, or 'exit' to quit.\n"
            )
            while True:
                try:
                    user_input = input("You: ").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\nBye!")
                    break
                if not user_input:
                    continue
                if user_input.lower() in {"exit", "quit"}:
                    print("Bye!")
                    break
                if user_input == "/reset":
                    session.reset()
                    print("Agent conversation history cleared.\n")
                    continue
                _print_agent_turn(session.run_turn_sync(user_input))
        finally:
            session.close()
        return 0

    return 1


def _print_agent_turn(turn: Any) -> None:
    """Print tool traces, answer, and sources for an agent turn."""
    if turn.tool_calls:
        print("\nTool calls:")
        for idx, tc in enumerate(turn.tool_calls, start=1):
            print(f"  [{idx}] {tc.tool_name}({tc.tool_kwargs})")
    print(f"\nAssistant:\n{turn.answer}\n")
    if turn.sources:
        print("Sources:")
        for idx, src in enumerate(turn.sources, start=1):
            score_str = f"{src.score:.4f}" if src.score is not None else "n/a"
            preview = " ".join(src.text.split())[:140]
            print(f"  [{idx}] {src.file_name} (score={score_str}): {preview}...")
        print()


if __name__ == "__main__":
    sys.exit(main())
