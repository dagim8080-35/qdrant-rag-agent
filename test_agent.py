"""Offline tests for the integrating LlamaIndex FunctionAgent (agent.py)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence
from unittest.mock import patch

import pytest
from llama_index.core.base.llms.types import (
    ChatMessage,
    ChatResponse,
    CompletionResponse,
    LLMMetadata,
    MessageRole,
)
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.llms.function_calling import FunctionCallingLLM, ToolSelection
from pydantic import PrivateAttr
from qdrant_client import QdrantClient

import agent as rag_agent
import rag


class ScriptedFunctionLLM(FunctionCallingLLM):
    """Deterministic FunctionCallingLLM double for offline FunctionAgent testing."""

    _steps: list[tuple[str, list[ToolSelection]]] = PrivateAttr(default_factory=list)
    _seen_messages: list[list[ChatMessage]] = PrivateAttr(default_factory=list)

    def __init__(self, steps: list[tuple[str, list[ToolSelection]]]) -> None:
        super().__init__()
        self._steps = list(steps)
        self._seen_messages = []

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(
            context_window=8192,
            num_output=512,
            is_chat_model=True,
            is_function_calling_model=True,
            model_name="scripted-test-llm",
        )

    def _next_response(self, messages: Sequence[ChatMessage]) -> ChatResponse:
        self._seen_messages.append(list(messages))
        text, tool_calls = self._steps.pop(0)
        msg = ChatMessage(
            role=MessageRole.ASSISTANT,
            content=text,
            additional_kwargs={"tool_calls": tool_calls},
        )
        return ChatResponse(message=msg)

    def chat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponse:
        return ChatResponse(
            message=ChatMessage(
                role=MessageRole.ASSISTANT,
                content="Synthesized answer from retrieved context.",
            )
        )

    async def achat(
        self, messages: Sequence[ChatMessage], **kwargs: Any
    ) -> ChatResponse:
        return self.chat(messages, **kwargs)

    def complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponse:
        return CompletionResponse(text="Synthesized completion.")

    async def acomplete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponse:
        return self.complete(prompt, formatted=formatted, **kwargs)

    def stream_chat(self, messages: Sequence[ChatMessage], **kwargs: Any):
        raise NotImplementedError

    async def astream_chat(self, messages: Sequence[ChatMessage], **kwargs: Any):
        raise NotImplementedError

    def stream_complete(self, prompt: str, formatted: bool = False, **kwargs: Any):
        raise NotImplementedError

    async def astream_complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ):
        raise NotImplementedError

    def _prepare_chat_with_tools(
        self,
        tools: Sequence[Any],
        user_msg: str | ChatMessage | None = None,
        chat_history: list[ChatMessage] | None = None,
        verbose: bool = False,
        allow_parallel_tool_calls: bool = False,
        tool_required: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        msgs = list(chat_history or [])
        if user_msg is not None:
            msgs.append(
                ChatMessage(role=MessageRole.USER, content=user_msg)
                if isinstance(user_msg, str)
                else user_msg
            )
        return {"messages": msgs}

    def chat_with_tools(
        self,
        tools: Sequence[Any],
        user_msg: str | ChatMessage | None = None,
        chat_history: list[ChatMessage] | None = None,
        verbose: bool = False,
        allow_parallel_tool_calls: bool = False,
        tool_required: bool = False,
        **kwargs: Any,
    ) -> ChatResponse:
        prepared = self._prepare_chat_with_tools(
            tools, user_msg=user_msg, chat_history=chat_history
        )
        return self._next_response(prepared["messages"])

    async def achat_with_tools(
        self,
        tools: Sequence[Any],
        user_msg: str | ChatMessage | None = None,
        chat_history: list[ChatMessage] | None = None,
        verbose: bool = False,
        allow_parallel_tool_calls: bool = False,
        tool_required: bool = False,
        **kwargs: Any,
    ) -> ChatResponse:
        return self.chat_with_tools(
            tools, user_msg=user_msg, chat_history=chat_history
        )

    def get_tool_calls_from_response(
        self,
        response: ChatResponse,
        error_on_no_tool_call: bool = True,
        **kwargs: Any,
    ) -> list[ToolSelection]:
        return list(response.message.additional_kwargs.get("tool_calls") or [])


def test_agent_exposes_only_local_file_and_qdrant_tools(tmp_path: Path) -> None:
    cfg = rag.RagConfig(
        data_dir=tmp_path,
        qdrant_collection="scoped_tools_test",
    )
    mem_client = QdrantClient(":memory:")
    try:
        session = rag_agent.RagAgentSession(
            cfg,
            client=mem_client,
            llm=ScriptedFunctionLLM(steps=[]),
            embed_model=MockEmbedding(embed_dim=8),
        )
        tool_names = [tool.metadata.name for tool in session.agent.tools]
        assert tool_names == [
            "search_knowledge_base",
            "list_documents",
            "read_document",
            "ingest_documents",
            "get_storage_status",
        ]
        assert "ingest_url" not in tool_names
    finally:
        mem_client.close()


def test_agent_chains_tools_maintains_context_and_records_traces(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "notes.md").write_text(
        "# External Storage\nVectors are persisted in Qdrant Cloud.",
        encoding="utf-8",
    )

    cfg = rag.RagConfig(
        data_dir=data_dir,
        qdrant_local_path=tmp_path / "qdrant",
        qdrant_collection="agent_test_docs",
        top_k=2,
    )
    scripted_llm = ScriptedFunctionLLM(
        steps=[
            # Turn 1: list -> ingest -> search -> final answer
            (
                "",
                [
                    ToolSelection(
                        tool_id="tc1",
                        tool_name="list_documents",
                        tool_kwargs={},
                    )
                ],
            ),
            (
                "",
                [
                    ToolSelection(
                        tool_id="tc2",
                        tool_name="ingest_documents",
                        tool_kwargs={"rebuild": False},
                    )
                ],
            ),
            (
                "",
                [
                    ToolSelection(
                        tool_id="tc3",
                        tool_name="search_knowledge_base",
                        tool_kwargs={"query": "Where are vectors persisted?"},
                    )
                ],
            ),
            ("Vectors are persisted in Qdrant Cloud (see notes.md).", []),
            # Turn 2: read_document -> final answer (verifying context memory)
            (
                "",
                [
                    ToolSelection(
                        tool_id="tc4",
                        tool_name="read_document",
                        tool_kwargs={"filename": "notes.md"},
                    )
                ],
            ),
            ("I checked notes.md and confirmed it covers Qdrant Cloud.", []),
        ]
    )
    embed = MockEmbedding(embed_dim=8)
    client = rag.create_qdrant_client(cfg)
    try:
        session = rag_agent.RagAgentSession(
            cfg, client=client, llm=scripted_llm, embed_model=embed
        )
        turn1 = session.run_turn_sync("Index my docs and tell me where vectors are stored.")
        assert [t.tool_name for t in turn1.tool_calls] == [
            "list_documents",
            "ingest_documents",
            "search_knowledge_base",
        ]
        assert "Qdrant Cloud" in turn1.answer
        assert len(turn1.sources) >= 1
        assert turn1.sources[0].file_name == "notes.md"

        turn2 = session.run_turn_sync("Open that file directly and verify.")
        assert [t.tool_name for t in turn2.tool_calls] == ["read_document"]
        assert "notes.md" in turn2.tool_calls[0].output or "External Storage" in turn2.tool_calls[0].output
        # Turn 2 LLM input should retain Turn 1 history in Context
        turn2_first_input = " ".join(
            str(m.content or "") for m in scripted_llm._seen_messages[4]
        )
        assert "Index my docs" in turn2_first_input

        session.reset()
        assert session._turn_sources == []
    finally:
        client.close()


def test_cli_agent_one_shot(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("QDRANT_LOCAL_PATH=./qdrant\n", encoding="utf-8")

    fake_turn = rag_agent.AgentTurnResult(
        answer="Checked Qdrant status.",
        tool_calls=(
            rag_agent.ToolTrace(
                tool_name="get_storage_status",
                tool_kwargs={},
                output="Collection: rag_documents",
            ),
        ),
        sources=(),
    )
    with patch("agent.RagAgentSession") as mock_session_cls:
        mock_session_cls.return_value.run_turn_sync.return_value = fake_turn
        rc = rag.main(["--env-file", str(env_file), "agent", "Check status"])

    assert rc == 0
    captured = capsys.readouterr().out
    assert "get_storage_status" in captured
    assert "Checked Qdrant status." in captured
