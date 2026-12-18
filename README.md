# Canova · AI Study Companion (LlamaIndex + Qdrant Cloud + PostgreSQL)

**Canova** is an AI Study Companion and Retrieval-Augmented Generation (RAG) workspace built with **LlamaIndex**, **Google Gemini**, **Qdrant Cloud** (external vector storage), and **PostgreSQL / Supabase**, served via a lightweight single-server **FastAPI + Next.js** app (with optional **Streamlit** and **CLI** interfaces).

## Architecture & Data Flow

![Canova Architecture Flowchart](docs/architecture.svg)

## Key Features

- **Chat & Study Modes:** Switch between **Assistant** (integrating `FunctionAgent` with document/storage tools) and **Notes Only** (strictly grounded Qdrant RAG answers with LaTeX math rendering and animated streaming replies).
- **Automatic Deduplicating Indexing:** Uploading files via **`+`** or drag-and-drop automatically tracks SHA-256 file hashes so unchanged files are skipped, modified files are refreshed cleanly, and deleted files are removed from Qdrant Cloud immediately.
- **Quiz Maker & Study Stats:** Generate 3–15 grounded multiple-choice questions from your notes with instant grading, score gauge, accuracy trend chart, and per-topic mastery analytics.
- **Persistent History:** Chat threads, messages, quizzes, and study stats persist in **PostgreSQL** (`DATABASE_URL`, e.g., Supabase/Neon) with automatic local `canova.db` fallback and per-thread **Archive / Unarchive / Delete / Clear** controls.

## Files

- `app.py` — FastAPI single-server backend serving the static Canova UI (`web/out/`) and `/api/*` endpoints
- `rag.py` — Qdrant Cloud connection, SHA-256 incremental ingestion, vector cleanup, RAG query/chat engine, and CLI
- `agent.py` — Integrating LlamaIndex `FunctionAgent` with Qdrant and local document tools
- `quiz.py` — Grounded MCQ quiz generator, grader, and study analytics engine
- `db.py` — SQLAlchemy + `psycopg` persistence layer (`chat_threads`, `chat_messages`, `quizzes`, `quiz_attempts`)
- `web/` — Next.js App Router + `assistant-ui` frontend (Dark/Light Gold + Brown + Blue-Black theme)
- `run_nextjs.py` — Lightweight single-server launcher (`http://127.0.0.1:8000`)
- `streamlit_app.py` — Optional Streamlit frontend
- `data/` — Course documents (`.pdf`, `.txt`, `.md`, `.markdown`, `.docx`)
- `thunder-collection_canova.json` / `canova-postman-collection.json` — Ready-to-import API test collections
- `.env.example` — Environment configuration template
- `requirements.txt` — Python dependencies

## Setup

1. **Install Python dependencies:**
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. **Create `.env` from `.env.example`:**
   ```powershell
   Copy-Item .env.example .env
   ```
   Fill in:
   - `GEMINI_API_KEY` from Google AI Studio
   - `QDRANT_URL` and `QDRANT_API_KEY` from your [Qdrant Cloud](https://cloud.qdrant.io) cluster
   - `DATABASE_URL` (`postgresql://...` from Supabase, Neon, Railway, or local Postgres; falls back to `canova.db` if omitted)

## Usage

Run from `qdrant_rag/`:

```powershell
# Launch Canova web app (http://127.0.0.1:8000)
python run_nextjs.py

# Or use the CLI directly
python rag.py status
python rag.py ingest
python rag.py query "Summarize key concepts from my notes"
python rag.py agent
```
