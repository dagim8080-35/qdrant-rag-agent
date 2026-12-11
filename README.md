# Simple LlamaIndex RAG with Qdrant Cloud

A minimal, standalone Retrieval-Augmented Generation (RAG) & integrating `FunctionAgent` system using **LlamaIndex**, **Google Gemini**, and **Qdrant Cloud** as external vector storage, with **Next.js**, **Streamlit**, and **CLI** interfaces.

## Architecture & Data Flow

```mermaid
flowchart TD
    subgraph UI["User Interfaces"]
        NextJS["Next.js Web App (web/ :3000)"] -->|"/api/* proxy"| FastAPI["FastAPI Backend (app.py :8000)"]
        Streamlit["Streamlit UI (streamlit_app.py :8501)"]
        CLI["CLI (rag.py: status, ingest, query, chat, agent)"]
    end

    subgraph Core["Orchestration & Modes"]
        Agent["Integrating Agent (agent.py: FunctionAgent + ChatMemoryBuffer)"]
        DirectRAG["Direct RAG Engine (rag.py: query & chat)"]
    end

    FastAPI --> Agent
    FastAPI --> DirectRAG
    Streamlit --> Agent
    Streamlit --> DirectRAG
    CLI --> Agent
    CLI --> DirectRAG

    subgraph Tools["Agent Tools (Scoped to Local Files & Qdrant)"]
        T1["search_knowledge_base"]
        T2["list_documents / read_document"]
        T3["ingest_documents"]
        T4["get_storage_status"]
    end

    Agent --> Tools

    subgraph Pipeline["Document Ingestion & External Storage"]
        DataDir["Local Documents (data/: .pdf, .txt, .md, .docx)"] --> Reader["SimpleDirectoryReader + SentenceSplitter"]
        Reader --> EmbedModel["Gemini Embeddings (gemini-embedding-2)"]
        EmbedModel --> Qdrant[("Qdrant Cloud (QdrantVectorStore: rag_documents)")]
    end

    T2 --> DataDir
    T3 --> Reader
    T1 --> Qdrant
    T4 --> Qdrant
    DirectRAG --> Qdrant

    GeminiLLM["Gemini LLM (gemini-3.5-flash-lite)"]
    Agent <-->|"Tool selection & final answer"| GeminiLLM
    DirectRAG <-->|"Context + query"| GeminiLLM
```

## Files

- `rag.py` — Ingestion, querying, interactive chat, agent CLI, and collection status
- `agent.py` — Integrating LlamaIndex `FunctionAgent` with RAG, local file, and Qdrant tools
- `app.py` — FastAPI backend serving `/api/*` for Next.js (and optional `/static` UI)
- `web/` — Next.js App Router frontend (Agent mode + Direct RAG mode)
- `run_nextjs.py` — Launches FastAPI (`:8000`) + Next.js (`:3000`) together
- `streamlit_app.py` — Streamlit web frontend (Agent mode + Direct RAG mode)
- `static/` — Web frontend (`index.html`, `styles.css`, `app.js`)
- `data/` — Put your `.pdf`, `.txt`, `.md`, `.markdown`, or `.docx` documents here
- `.env.example` — Environment configuration template
- `requirements.txt` — Python dependencies
- `test_rag.py` / `test_agent.py` / `test_app.py` / `test_streamlit_app.py` — Offline automated tests

## Setup

1. **Install dependencies** (if not already installed in the workspace `.venv`):
   ```powershell
   ..\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. **Create `.env` from `.env.example`**:
   ```powershell
   Copy-Item .env.example .env
   ```
   Fill in:
   - `GEMINI_API_KEY` from Google AI Studio
   - `QDRANT_URL` and `QDRANT_API_KEY` from your [Qdrant Cloud](https://cloud.qdrant.io) cluster

   > For quick local testing without a Qdrant Cloud account, leave `QDRANT_URL` blank and set `QDRANT_LOCAL_PATH=./qdrant_storage`.

## Usage

Run commands from inside `qdrant_rag/`:

```powershell
# 1. Verify Qdrant connection & collection status
..\.venv\Scripts\python.exe rag.py status

# 2. Ingest documents from ./data into Qdrant Cloud
..\.venv\Scripts\python.exe rag.py ingest
..\.venv\Scripts\python.exe rag.py ingest --rebuild

# 3. Ask a question (queries Qdrant Cloud directly, no re-ingestion)
..\.venv\Scripts\python.exe rag.py query "How does external storage work?"

# 4. Start an interactive CLI chat session or integrating agent
..\.venv\Scripts\python.exe rag.py chat
..\.venv\Scripts\python.exe rag.py agent
..\.venv\Scripts\python.exe rag.py agent "List my documents and summarize external storage."

# 5. Launch the Next.js + FastAPI UI (http://127.0.0.1:3000)
..\.venv\Scripts\python.exe run_nextjs.py

# 6. Or launch the Streamlit UI (http://127.0.0.1:8501)
..\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

## Run Tests

```powershell
..\.venv\Scripts\python.exe -m pytest test_rag.py test_agent.py test_app.py test_streamlit_app.py -v
```
