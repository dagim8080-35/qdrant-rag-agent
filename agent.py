"""Integrating LlamaIndex FunctionAgent with Qdrant RAG and local document tools."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llama_index.core import SimpleDirectoryReader
from llama_index.core.agent.workflow import FunctionAgent, ToolCallResult
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.llms.llm import LLM
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.tools import FunctionTool
from qdrant_client import QdrantClient

import rag

AGENT_SYSTEM_PROMPT = (
    "You are Canova, an intelligent, integrating RAG assistant backed by Qdrant Cloud and LlamaIndex.\n"
    "For every user request:\n"
    "1. Analyze what the user is asking for and decide whether you need tools or can respond directly.\n"
    "2. Use `search_knowledge_base` whenever a question may be answered by the provided documents.\n"
    "3. Use `list_documents`, `read_document`, `ingest_documents`, or `get_storage_status` to "
    "inspect provided local files, check Qdrant storage, or index local documents in `data/`.\n"
    "4. Chain multiple tool calls when helpful (for example: list documents before reading a "
    "specific file, or ingest newly added files and then search them).\n"
    "5. Maintain conversation context across turns, cite source filenames when answering from retrieved "
    "documents, and clearly state if information is missing or a tool fails."
)


@dataclass(frozen=True)
class ToolTrace:
    """Recorded tool invocation and output from an agent turn."""

    tool_name: str
    tool_kwargs: dict[str, Any]
    output: str


@dataclass(frozen=True)
class AgentTurnResult:
    """Final answer, tool-call trace, and retrieved RAG sources for one agent turn."""

    answer: str
    tool_calls: tuple[ToolTrace, ...]
    sources: tuple[rag.SourceSnippet, ...]


def _run_async(coro: Any) -> Any:
    """Run an async coroutine safely whether or not an event loop is already active."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


class RagAgentSession:
    """Stateful multi-turn LlamaIndex FunctionAgent with Qdrant RAG and local document tools."""

    def __init__(
        self,
        config: rag.RagConfig,
        *,
        client: QdrantClient | None = None,
        llm: LLM | None = None,
        embed_model: BaseEmbedding | None = None,
    ) -> None:
        self.config = config
        self._external_client = client
        self._owned_client = client is None
        self._client = client or rag.create_qdrant_client(config)
        self._llm_override = llm
        self._embed_override = embed_model

        resolved_llm, resolved_embed = rag.configure_models(
            config,
            llm=llm,
            embed_model=embed_model,
            system_prompt=None,
        )
        self._llm = resolved_llm
        self._embed_model = resolved_embed
        self._turn_sources: list[rag.SourceSnippet] = []

        self.agent = FunctionAgent(
            name="QdrantRagAgent",
            description=(
                "An integrating RAG agent that searches Qdrant Cloud, inspects provided "
                "local documents, and indexes local files from data/."
            ),
            system_prompt=AGENT_SYSTEM_PROMPT,
            tools=self._build_tools(),
            llm=resolved_llm,
            streaming=False,
        )
        self.memory = ChatMemoryBuffer.from_defaults(llm=resolved_llm)

    def close(self) -> None:
        """Close the underlying QdrantClient if owned by this session."""
        if self._owned_client and self._client is not None:
            self._client.close()
            self._client = None

    def reset(self) -> None:
        """Clear agent conversation history while keeping tools and storage intact."""
        self.memory = ChatMemoryBuffer.from_defaults(llm=self._llm)
        self._turn_sources.clear()

    def hydrate_history(self, turns: list[tuple[str, str]]) -> None:
        """Restore saved conversation turns into agent memory."""
        if not turns:
            return
        self.memory.set(rag.build_chat_history(turns))

    def _build_tools(self) -> list[FunctionTool]:
        """Construct the agent's Qdrant RAG, document inspection, and ingestion tools."""

        def search_knowledge_base(query: str) -> str:
            """Search the indexed Qdrant Cloud knowledge base for relevant facts and citations."""
            clean = query.strip()
            if not clean:
                return "Error: search query cannot be empty."
            try:
                index = rag.load_index(
                    self.config,
                    client=self._client,
                    llm=self._llm,
                    embed_model=self._embed_model,
                )
            except RuntimeError as exc:
                return str(exc)

            engine = index.as_query_engine(similarity_top_k=self.config.top_k)
            response = engine.query(clean)
            sources = rag.extract_sources(response)
            self._turn_sources.extend(sources)

            if not sources:
                return f"Answer: {str(response).strip()}\nSources: none retrieved."

            cited = "\n".join(
                f"- {s.file_name} (score={s.score:.4f}): {s.text[:260]}"
                if s.score is not None
                else f"- {s.file_name}: {s.text[:260]}"
                for s in sources
            )
            return f"Answer:\n{str(response).strip()}\n\nRetrieved chunks:\n{cited}"

        def list_documents() -> str:
            """List all supported document files in data_dir and report Qdrant collection status."""
            status = rag.get_status(self.config, client=self._client)
            if not self.config.data_dir.exists():
                files_block = f"Data directory '{self.config.data_dir}' does not exist."
            else:
                try:
                    files = rag.discover_files(self.config.data_dir)
                    files_block = "\n".join(
                        f"- {p.relative_to(self.config.data_dir)} ({p.stat().st_size} bytes)"
                        for p in files
                    )
                except ValueError:
                    files_block = "No supported files found in data_dir."

            return (
                f"Collection '{status.collection_name}': exists={status.collection_exists}, "
                f"stored_vectors={status.points_count}\n"
                f"Local files in {self.config.data_dir}:\n{files_block}"
            )

        def read_document(filename: str, max_chars: int = 4000) -> str:
            """Read text content from a specific file inside data_dir (.pdf, .txt, .md, .docx)."""
            if not self.config.data_dir.exists():
                return f"Data directory does not exist: {self.config.data_dir}"
            data_root = self.config.data_dir.resolve()
            raw_rel = Path(filename.strip())
            if raw_rel.is_absolute():
                return "Error: filename must be relative to the data directory."
            target = (data_root / raw_rel).resolve()
            if data_root not in target.parents or not target.is_file():
                return f"File not found in data directory: {filename}"
            if target.suffix.lower() not in rag.SUPPORTED_EXTENSIONS:
                return f"Unsupported file extension: {target.suffix}"

            docs = SimpleDirectoryReader(input_files=[str(target)]).load_data()
            text = "\n\n".join(doc.text for doc in docs if doc.text).strip()
            limit = max(200, min(max_chars, 12000))
            if len(text) > limit:
                return f"{text[:limit]}\n\n...[truncated; total {len(text)} chars]"
            return text or "(Document is empty)"

        def ingest_documents(rebuild: bool = False) -> str:
            """Index local documents from data_dir into Qdrant Cloud. Set rebuild=True to recreate the collection."""
            try:
                summary = rag.ingest(
                    self.config,
                    rebuild=rebuild,
                    client=self._client,
                    llm=self._llm,
                    embed_model=self._embed_model,
                )
            except (FileNotFoundError, ValueError) as exc:
                return f"Ingest skipped: {exc}"
            if not rebuild and summary.new_files == 0 and summary.updated_files == 0 and summary.removed_files == 0:
                return (
                    f"Index '{summary.collection_name}' is already up to date "
                    f"({summary.skipped_files} unchanged file(s), {summary.points_count} vectors stored)."
                )
            return (
                f"Ingested {summary.files_loaded} file(s) ({summary.documents_loaded} document(s)) "
                f"into Qdrant collection '{summary.collection_name}' "
                f"(new={summary.new_files}, updated={summary.updated_files}, "
                f"skipped={summary.skipped_files}, removed={summary.removed_files}, "
                f"{summary.points_count} vectors stored)."
            )

        def get_storage_status() -> str:
            """Check Qdrant Cloud connectivity, collection existence, vector count, and active models."""
            status = rag.get_status(self.config, client=self._client)
            return (
                f"Target: {status.target}\n"
                f"Collection: {status.collection_name}\n"
                f"Exists: {status.collection_exists}\n"
                f"Stored vectors: {status.points_count}\n"
                f"LLM: {self.config.gemini_model}\n"
                f"Embeddings: {self.config.gemini_embed_model}"
            )

        return [
            FunctionTool.from_defaults(fn=search_knowledge_base),
            FunctionTool.from_defaults(fn=list_documents),
            FunctionTool.from_defaults(fn=read_document),
            FunctionTool.from_defaults(fn=ingest_documents),
            FunctionTool.from_defaults(fn=get_storage_status),
        ]

    async def run_turn(self, message: str) -> AgentTurnResult:
        """Run a single conversational turn with the agent and record tool traces."""
        clean = message.strip()
        if not clean:
            raise ValueError("Message must not be empty.")

        self._turn_sources.clear()
        handler = self.agent.run(user_msg=clean, memory=self.memory)
        traces: list[ToolTrace] = []
        async for event in handler.stream_events():
            if isinstance(event, ToolCallResult):
                traces.append(
                    ToolTrace(
                        tool_name=event.tool_name,
                        tool_kwargs=dict(event.tool_kwargs or {}),
                        output=str(event.tool_output),
                    )
                )

        result = await handler
        answer = str(result).strip()
        deduped_sources = tuple(
            {
                (s.file_name, s.text): s
                for s in self._turn_sources
            }.values()
        )
        return AgentTurnResult(
            answer=answer,
            tool_calls=tuple(traces),
            sources=deduped_sources,
        )

    def run_turn_sync(self, message: str) -> AgentTurnResult:
        """Synchronous convenience wrapper around run_turn for CLI and Streamlit."""
        return _run_async(self.run_turn(message))
