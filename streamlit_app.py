"""Streamlit web frontend for the Qdrant Cloud LlamaIndex RAG system."""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import streamlit as st
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.llms.llm import LLM
from qdrant_client import QdrantClient

import agent as rag_agent
import rag

APP_DIR = Path(__file__).resolve().parent
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MODE_AGENT = "Agent (Tools + RAG)"
MODE_RAG = "Direct RAG Chat"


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


def list_data_files(data_dir: Path) -> list[Path]:
    """Return supported document paths inside data_dir without raising on empty dirs."""
    if not data_dir.exists():
        return []
    try:
        return rag.discover_files(data_dir)
    except ValueError:
        return []


def save_uploaded_file(data_dir: Path, raw_name: str, data: bytes) -> Path:
    """Validate and save an uploaded document into data_dir."""
    name = rag.validate_data_filename(raw_name)
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError(f"File {name!r} exceeds the 10 MB upload limit.")

    root = data_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    dest = (root / name).resolve()
    if dest.parent != root:
        raise ValueError("Invalid upload destination.")
    dest.write_bytes(data)
    return dest


@st.cache_resource(show_spinner=False)
def _cached_qdrant_client(
    qdrant_url: str,
    qdrant_api_key: str,
    qdrant_local_path: str | None,
    qdrant_timeout: int,
) -> QdrantClient:
    cfg = rag.RagConfig(
        qdrant_url=qdrant_url,
        qdrant_api_key=qdrant_api_key,
        qdrant_local_path=Path(qdrant_local_path) if qdrant_local_path else None,
        qdrant_timeout=qdrant_timeout,
    )
    return rag.create_qdrant_client(cfg)


def get_client(config: rag.RagConfig) -> QdrantClient:
    """Return a cached QdrantClient matching the active configuration."""
    return _cached_qdrant_client(
        config.qdrant_url,
        config.qdrant_api_key,
        str(config.qdrant_local_path) if config.qdrant_local_path else None,
        config.qdrant_timeout,
    )


def format_bytes(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.1f} MB"


_CODE_SPLIT_RE = re.compile(r"(```[\s\S]*?```|`[^`\n]+`)")
_DISPLAY_LATEX_RE = re.compile(r"\\\[([\s\S]*?)\\\]")
_INLINE_LATEX_RE = re.compile(r"\\\(([\s\S]*?)\\\)")
_SINGLE_DOLLAR_RE = re.compile(r"(?<!\\)(?<!\$)\$(?!\$)([^\n$]+?)(?<!\\)\$(?!\$)")


def normalize_latex_delimiters(text: str) -> str:
    """Normalize LaTeX math delimiters outside code spans so Streamlit renders math without raw $."""
    segments = _CODE_SPLIT_RE.split(text)
    out: list[str] = []
    for idx, segment in enumerate(segments):
        if idx % 2 == 1:
            out.append(segment)
            continue
        cleaned = _DISPLAY_LATEX_RE.sub(
            lambda m: f"\n$$\n{m.group(1).strip()}\n$$\n", segment
        )
        cleaned = _INLINE_LATEX_RE.sub(lambda m: f"${m.group(1).strip()}$", cleaned)
        cleaned = _SINGLE_DOLLAR_RE.sub(
            lambda m: m.group(0)
            if not m.group(1).strip() or re.fullmatch(r"\d[\d,.\s]*", m.group(1).strip())
            else f"${m.group(1).strip()}$",
            cleaned,
        )
        out.append(cleaned)
    return "".join(out)


def run_chat_turn(
    config: rag.RagConfig,
    prompt: str,
    *,
    client: QdrantClient,
    llm: LLM | None = None,
    embed_model: BaseEmbedding | None = None,
) -> dict[str, Any]:
    """Execute one chat turn via st.session_state['chat_engine'] and return answer + sources."""
    if st.session_state.get("chat_engine") is None:
        st.session_state["chat_engine"] = rag.create_chat_engine(
            config,
            client=client,
            llm=llm,
            embed_model=embed_model,
        )

    response = st.session_state["chat_engine"].chat(prompt)
    sources = [
        {
            "file_name": src.file_name,
            "score": src.score,
            "text": src.text,
        }
        for src in rag.extract_sources(response)
    ]
    return {
        "role": "assistant",
        "content": str(response).strip(),
        "sources": sources,
        "tool_calls": [],
    }


def run_agent_turn(
    config: rag.RagConfig,
    prompt: str,
    *,
    client: QdrantClient,
    llm: LLM | None = None,
    embed_model: BaseEmbedding | None = None,
) -> dict[str, Any]:
    """Execute one integrating FunctionAgent turn and return answer, tool traces, and sources."""
    session = st.session_state.get("agent_session")
    if session is None:
        session = rag_agent.RagAgentSession(
            config,
            client=client,
            llm=llm,
            embed_model=embed_model,
        )
        st.session_state["agent_session"] = session

    turn = session.run_turn_sync(prompt)
    return {
        "role": "assistant",
        "content": turn.answer,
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


def _render_tool_calls(tool_calls: list[dict[str, Any]]) -> None:
    if not tool_calls:
        return
    with st.expander(f"Tool Calls ({len(tool_calls)})"):
        for idx, tc in enumerate(tool_calls, start=1):
            kwargs = tc.get("tool_kwargs") or {}
            st.markdown(f"**{idx}. `{tc['tool_name']}`** · `{kwargs}`")
            output = tc.get("output", "")
            st.caption(output[:320] + ("…" if len(output) > 320 else ""))


def _render_sources(sources: list[dict[str, Any]]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for src in sources:
            score = src.get("score")
            score_label = f"{score:.4f}" if isinstance(score, (int, float)) else "n/a"
            st.markdown(f"**{src['file_name']}** · `score {score_label}`")
            text = src.get("text", "")
            st.caption(text[:320] + ("…" if len(text) > 320 else ""))


def main() -> None:
    st.set_page_config(
        page_title="Qdrant Cloud RAG · LlamaIndex",
        page_icon="🔎",
        layout="wide",
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "chat_engine" not in st.session_state:
        st.session_state.chat_engine = None
    if "agent_session" not in st.session_state:
        st.session_state.agent_session = None
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None

    config = load_runtime_config()

    try:
        client = get_client(config)
        status = rag.get_status(config, client=client)
        status_error = None
    except Exception as exc:
        client = None
        status = None
        status_error = str(exc)

    with st.sidebar:
        st.title("🔎 Qdrant RAG Agent")
        st.caption("LlamaIndex · Google Gemini · Qdrant Cloud")

        mode = st.radio(
            "Assistant Mode",
            [MODE_AGENT, MODE_RAG],
            index=0,
            help="Agent mode lets the LLM decide which tools to call (RAG search, local file inspection, ingestion, status).",
        )

        if status_error:
            st.error(f"Qdrant disconnected: {status_error}")
        elif status is not None:
            if status.collection_exists and status.points_count > 0:
                st.success(f"Ready · {status.points_count} vectors in `{status.collection_name}`")
            else:
                st.warning(f"Collection `{status.collection_name}` is empty. Run Ingest below.")

            col1, col2 = st.columns(2)
            col1.metric("Vectors", status.points_count)
            col2.metric("Collection", status.collection_name)
            st.caption(f"LLM: `{config.gemini_model}`  \nEmbed: `{config.gemini_embed_model}`")
            st.caption(f"Target: `{status.target}`")

        if st.button("Refresh Status", use_container_width=True):
            st.rerun()

        st.divider()
        st.subheader("Documents")

        uploaded_files = st.file_uploader(
            "Upload documents",
            type=[ext.lstrip(".") for ext in rag.SUPPORTED_EXTENSIONS],
            accept_multiple_files=True,
            help="Supported: .pdf, .txt, .md, .markdown, .docx (max 10 MB each)",
        )
        if uploaded_files and st.button("Save Uploaded Files", use_container_width=True):
            saved_count = 0
            for uploaded in uploaded_files:
                try:
                    save_uploaded_file(config.data_dir, uploaded.name, uploaded.getvalue())
                    saved_count += 1
                except ValueError as exc:
                    st.error(str(exc))
            if saved_count:
                st.success(f"Saved {saved_count} file(s) to data/. Click Ingest to index.")
                st.rerun()

        files = list_data_files(config.data_dir)
        st.caption(f"{len(files)} file(s) in `data/`")
        for path in files:
            rel = str(path.relative_to(config.data_dir)).replace("\\", "/")
            fcol1, fcol2 = st.columns([4, 1])
            fcol1.text(f"{rel} ({format_bytes(path.stat().st_size)})")
            if "/" not in rel and fcol2.button("✕", key=f"del_{rel}", help=f"Delete {rel}"):
                path.unlink()
                st.rerun()

        b1, b2 = st.columns(2)
        if b1.button("Ingest", type="primary", use_container_width=True, disabled=client is None):
            with st.spinner("Embedding & uploading to Qdrant…"):
                try:
                    summary = rag.ingest(config, rebuild=False, client=client)
                    st.session_state.chat_engine = None
                    st.success(
                        f"Ingested {summary.files_loaded} file(s) ({summary.points_count} vectors)."
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

        if b2.button("Rebuild", use_container_width=True, disabled=client is None):
            with st.spinner("Rebuilding Qdrant collection…"):
                try:
                    summary = rag.ingest(config, rebuild=True, client=client)
                    st.session_state.chat_engine = None
                    st.success(
                        f"Rebuilt collection with {summary.files_loaded} file(s) ({summary.points_count} vectors)."
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

        st.divider()
        if st.button("New Chat", use_container_width=True):
            if st.session_state.chat_engine is not None:
                st.session_state.chat_engine.reset()
            if st.session_state.agent_session is not None:
                st.session_state.agent_session.reset()
            st.session_state.chat_engine = None
            st.session_state.messages = []
            st.rerun()

    st.header("Knowledge Base Agent" if mode == MODE_AGENT else "Knowledge Base Chat")
    st.caption(
        "Analyzes your request, chooses tools (Qdrant RAG search, local files, ingestion), and keeps conversation context."
        if mode == MODE_AGENT
        else "Ask questions grounded in vectors retrieved from Qdrant Cloud."
    )

    if not st.session_state.messages:
        st.info("Upload documents in the sidebar, click **Ingest**, or try a starter prompt:")
        starters = [
            "Check Qdrant status and list my documents.",
            "How does external storage work?",
            "Read sample_notes.md and summarize supported file types.",
        ]
        cols = st.columns(len(starters))
        for idx, starter in enumerate(starters):
            if cols[idx].button(starter, use_container_width=True):
                st.session_state.pending_prompt = starter
                st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(normalize_latex_delimiters(msg["content"]))
            if msg["role"] == "assistant":
                _render_tool_calls(msg.get("tool_calls", []))
                _render_sources(msg.get("sources", []))

    user_input = st.chat_input("Ask a question or give the agent a task…")
    prompt = user_input or st.session_state.pending_prompt
    if prompt:
        st.session_state.pending_prompt = None
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            if client is None:
                err_msg = status_error or "Qdrant client is not configured."
                st.error(err_msg)
                st.session_state.messages.append(
                    {"role": "assistant", "content": err_msg, "tool_calls": [], "sources": []}
                )
            else:
                spinner_text = (
                    "Agent thinking & running tools…"
                    if mode == MODE_AGENT
                    else "Searching Qdrant & generating answer…"
                )
                with st.spinner(spinner_text):
                    try:
                        reply = (
                            run_agent_turn(config, prompt, client=client)
                            if mode == MODE_AGENT
                            else run_chat_turn(config, prompt, client=client)
                        )
                        st.markdown(normalize_latex_delimiters(reply["content"]))
                        _render_tool_calls(reply.get("tool_calls", []))
                        _render_sources(reply["sources"])
                        st.session_state.messages.append(reply)
                        if any(
                            tc["tool_name"] == "ingest_documents"
                            for tc in reply.get("tool_calls", [])
                        ):
                            st.rerun()
                    except Exception as exc:
                        err_text = f"Error: {exc}"
                        st.error(err_text)
                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": err_text,
                                "tool_calls": [],
                                "sources": [],
                            }
                        )


if __name__ == "__main__":
    main()
