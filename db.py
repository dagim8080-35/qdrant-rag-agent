"""Database persistence layer for Canova chat histories, quizzes, and study stats."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import (
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    delete,
    event,
    select,
    text,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

MAX_THREADS = 100
MAX_QUIZZES = 60
MAX_ATTEMPTS = 200


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _iso_or_now(raw: str | None = None) -> str:
    if raw and str(raw).strip():
        return str(raw).strip()
    return _utcnow().isoformat()


def normalize_database_url(raw_url: str) -> str:
    """Normalize PostgreSQL and SQLite URLs for SQLAlchemy + psycopg v3."""
    cleaned = raw_url.strip()
    if cleaned.startswith("postgres://"):
        return "postgresql+psycopg://" + cleaned[len("postgres://") :]
    if cleaned.startswith("postgresql://"):
        return "postgresql+psycopg://" + cleaned[len("postgresql://") :]
    if cleaned.startswith("postgresql+psycopg2://"):
        return "postgresql+psycopg://" + cleaned[len("postgresql+psycopg2://") :]
    return cleaned


def detect_db_backend(url: str) -> str:
    """Return human-readable database backend identifier."""
    lower = url.strip().lower()
    if lower.startswith("postgresql"):
        return "postgresql"
    if lower.startswith("sqlite"):
        return "sqlite"
    return "database"


def extract_title_from_text(text_value: str) -> str:
    """Build a short thread title from the first user prompt."""
    collapsed = " ".join(text_value.split()).strip()
    if not collapsed:
        return "New Conversation"
    if len(collapsed) <= 44:
        return collapsed
    return collapsed[:44].rstrip() + "..."


def _extract_plain_text_from_item(item: dict[str, Any]) -> str:
    msg = item.get("message") if isinstance(item.get("message"), dict) else item
    content = msg.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                txt = str(part.get("text", "")).strip()
                if txt:
                    parts.append(txt)
        return "\n".join(parts).strip()
    return ""


class Base(DeclarativeBase):
    """SQLAlchemy ORM declarative base for Canova."""


class ChatThreadRow(Base):
    __tablename__ = "chat_threads"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    title: Mapped[str] = mapped_column(String(256), default="New Conversation")
    status: Mapped[str] = mapped_column(String(32), default="regular")
    mode: Mapped[str] = mapped_column(String(16), default="agent")
    session_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, index=True
    )


class ChatMessageRow(Base):
    __tablename__ = "chat_messages"
    __table_args__ = (
        UniqueConstraint("thread_id", "message_id", name="uq_canova_thread_message"),
    )

    pk: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    thread_id: Mapped[str] = mapped_column(
        String(128),
        ForeignKey("chat_threads.id", ondelete="CASCADE"),
        index=True,
    )
    message_id: Mapped[str] = mapped_column(String(128))
    parent_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    role: Mapped[str] = mapped_column(String(32))
    content_json: Mapped[str] = mapped_column(Text)
    sort_order: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class QuizRow(Base):
    __tablename__ = "quizzes"

    quiz_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    title: Mapped[str] = mapped_column(String(300))
    topic: Mapped[str] = mapped_column(String(300))
    difficulty: Mapped[str] = mapped_column(String(32))
    source_file: Mapped[str | None] = mapped_column(String(260), nullable=True)
    questions_json: Mapped[str] = mapped_column(Text)
    created_at: Mapped[str] = mapped_column(String(64), index=True)


class QuizAttemptRow(Base):
    __tablename__ = "quiz_attempts"

    attempt_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    quiz_id: Mapped[str] = mapped_column(String(64), index=True)
    title: Mapped[str] = mapped_column(String(300))
    topic: Mapped[str] = mapped_column(String(300))
    difficulty: Mapped[str] = mapped_column(String(32))
    source_file: Mapped[str | None] = mapped_column(String(260), nullable=True)
    score: Mapped[int] = mapped_column(Integer)
    total: Mapped[int] = mapped_column(Integer)
    accuracy_pct: Mapped[float] = mapped_column(Float)
    grade_label: Mapped[str] = mapped_column(String(64))
    duration_seconds: Mapped[float] = mapped_column(Float)
    avg_seconds_per_question: Mapped[float] = mapped_column(Float)
    topic_breakdown_json: Mapped[str] = mapped_column(Text)
    source_breakdown_json: Mapped[str] = mapped_column(Text)
    weak_topics_json: Mapped[str] = mapped_column(Text)
    completed_at: Mapped[str] = mapped_column(String(64), index=True)


class DatabaseManager:
    """Thread-safe SQLAlchemy repository for Canova chat threads and quiz statistics."""

    def __init__(self, database_url: str) -> None:
        self.url = normalize_database_url(database_url)
        self.backend = detect_db_backend(self.url)
        self.engine = self._create_engine(self.url, self.backend)
        self._session_factory = sessionmaker(
            bind=self.engine,
            autoflush=False,
            expire_on_commit=False,
        )
        self.init_schema()

    @staticmethod
    def _create_engine(url: str, backend: str) -> Engine:
        if backend == "sqlite":
            engine = create_engine(
                url,
                connect_args={"check_same_thread": False},
                future=True,
            )

            @event.listens_for(engine, "connect")
            def _enable_sqlite_fks(dbapi_conn, _connection_record) -> None:
                cursor = dbapi_conn.cursor()
                cursor.execute("PRAGMA foreign_keys=ON")
                cursor.close()

            return engine

        return create_engine(
            url,
            pool_pre_ping=True,
            pool_size=5,
            max_overflow=5,
            pool_recycle=300,
            future=True,
        )

    def init_schema(self) -> None:
        """Create database tables if they do not already exist."""
        Base.metadata.create_all(self.engine)

    def ping(self) -> bool:
        """Verify active database connectivity."""
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    def close(self) -> None:
        """Dispose connection pool handles cleanly."""
        self.engine.dispose()

    def _session(self) -> Session:
        return self._session_factory()

    # ------------------------------------------------------------------
    # Chat threads & messages
    # ------------------------------------------------------------------

    @staticmethod
    def _thread_to_dict(row: ChatThreadRow) -> dict[str, Any]:
        return {
            "remoteId": row.id,
            "externalId": row.session_id,
            "status": row.status if row.status in ("regular", "archived") else "regular",
            "title": row.title,
            "mode": row.mode,
            "updatedAt": row.updated_at.isoformat() if row.updated_at else "",
        }

    def list_threads(self) -> list[dict[str, Any]]:
        with self._session() as session:
            rows = session.scalars(
                select(ChatThreadRow)
                .order_by(ChatThreadRow.updated_at.desc())
                .limit(MAX_THREADS)
            ).all()
            return [self._thread_to_dict(r) for r in rows]

    def initialize_thread(
        self,
        thread_id: str | None = None,
        *,
        title: str = "New Conversation",
        mode: str = "agent",
    ) -> dict[str, Any]:
        clean_id = (thread_id or "").strip() or uuid.uuid4().hex
        now = _utcnow()
        with self._session() as session:
            existing = session.get(ChatThreadRow, clean_id)
            if existing is None:
                row = ChatThreadRow(
                    id=clean_id,
                    title=(title or "New Conversation").strip()[:250] or "New Conversation",
                    status="regular",
                    mode=mode if mode in ("agent", "rag") else "agent",
                    session_id=clean_id,
                    created_at=now,
                    updated_at=now,
                )
                session.add(row)
                session.commit()
                return self._thread_to_dict(row)
            return self._thread_to_dict(existing)

    def get_thread(self, thread_id: str) -> dict[str, Any] | None:
        with self._session() as session:
            row = session.get(ChatThreadRow, thread_id)
            return self._thread_to_dict(row) if row is not None else None

    def update_thread(
        self,
        thread_id: str,
        *,
        title: str | None = None,
        status: str | None = None,
        mode: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any] | None:
        with self._session() as session:
            row = session.get(ChatThreadRow, thread_id)
            if row is None:
                return None
            if title is not None:
                clean_title = title.strip()[:250]
                if clean_title:
                    row.title = clean_title
            if status in ("regular", "archived"):
                row.status = status
            if mode in ("agent", "rag"):
                row.mode = mode
            if session_id is not None:
                row.session_id = session_id.strip() or None
            row.updated_at = _utcnow()
            session.commit()
            return self._thread_to_dict(row)

    def delete_thread(self, thread_id: str) -> bool:
        with self._session() as session:
            row = session.get(ChatThreadRow, thread_id)
            if row is None:
                return False
            session.delete(row)
            session.commit()
            return True

    def clear_threads(self) -> int:
        with self._session() as session:
            count = session.query(ChatThreadRow).count()
            session.execute(delete(ChatMessageRow))
            session.execute(delete(ChatThreadRow))
            session.commit()
            return int(count)

    def get_thread_messages(self, thread_id: str) -> dict[str, Any]:
        with self._session() as session:
            rows = session.scalars(
                select(ChatMessageRow)
                .where(ChatMessageRow.thread_id == thread_id)
                .order_by(ChatMessageRow.sort_order.asc(), ChatMessageRow.pk.asc())
            ).all()

            items: list[dict[str, Any]] = []
            head_id: str | None = None
            for row in rows:
                try:
                    parsed = json.loads(row.content_json)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict):
                    items.append(parsed)
                    head_id = row.message_id
            return {"headId": head_id, "messages": items}

    def append_thread_message(self, thread_id: str, item: dict[str, Any]) -> None:
        msg = item.get("message")
        if not isinstance(msg, dict):
            raise ValueError("Invalid message repository item.")

        message_id = str(msg.get("id") or "").strip()
        if not message_id:
            raise ValueError("Message is missing an 'id'.")

        parent_raw = item.get("parentId")
        parent_id = str(parent_raw) if parent_raw is not None else None
        role = str(msg.get("role") or "user").strip() or "user"
        payload = json.dumps(item)
        now = _utcnow()

        with self._session() as session:
            thread = session.get(ChatThreadRow, thread_id)
            if thread is None:
                thread = ChatThreadRow(
                    id=thread_id,
                    title="New Conversation",
                    status="regular",
                    mode="agent",
                    session_id=thread_id,
                    created_at=now,
                    updated_at=now,
                )
                session.add(thread)
                session.flush()

            existing = session.scalar(
                select(ChatMessageRow).where(
                    ChatMessageRow.thread_id == thread_id,
                    ChatMessageRow.message_id == message_id,
                )
            )
            if existing is not None:
                existing.parent_id = parent_id
                existing.role = role
                existing.content_json = payload
            else:
                max_order = session.scalar(
                    select(ChatMessageRow.sort_order)
                    .where(ChatMessageRow.thread_id == thread_id)
                    .order_by(ChatMessageRow.sort_order.desc())
                    .limit(1)
                )
                next_order = (max_order if max_order is not None else -1) + 1
                session.add(
                    ChatMessageRow(
                        thread_id=thread_id,
                        message_id=message_id,
                        parent_id=parent_id,
                        role=role,
                        content_json=payload,
                        sort_order=next_order,
                        created_at=now,
                    )
                )

            if role == "user" and thread.title == "New Conversation":
                plain = _extract_plain_text_from_item(item)
                if plain:
                    thread.title = extract_title_from_text(plain)

            thread.updated_at = now
            session.commit()

    def get_chat_history_turns(
        self, thread_id: str, limit: int = 20
    ) -> list[tuple[str, str]]:
        """Return ordered (role, plain_text) pairs for rehydrating backend memory."""
        repo = self.get_thread_messages(thread_id)
        turns: list[tuple[str, str]] = []
        for item in repo["messages"]:
            msg = item.get("message", {})
            role = str(msg.get("role") or "").strip()
            if role not in ("user", "assistant"):
                continue
            text_val = _extract_plain_text_from_item(item)
            if role == "assistant":
                # Strip rendered Sources footer before re-injecting into LLM memory
                marker = "\n\n---\n**Sources**\n"
                if marker in text_val:
                    text_val = text_val.split(marker, 1)[0].strip()
            if text_val:
                turns.append((role, text_val))
        return turns[-limit:]

    # ------------------------------------------------------------------
    # Quizzes & study stats
    # ------------------------------------------------------------------

    def save_quiz(self, quiz_dict: dict[str, Any]) -> None:
        quiz_id = str(quiz_dict["quiz_id"])
        questions_json = json.dumps(quiz_dict.get("questions", []))
        created_at = _iso_or_now(quiz_dict.get("created_at"))

        with self._session() as session:
            existing = session.get(QuizRow, quiz_id)
            if existing is None:
                session.add(
                    QuizRow(
                        quiz_id=quiz_id,
                        title=str(quiz_dict.get("title", "Quiz"))[:300],
                        topic=str(quiz_dict.get("topic", ""))[:300],
                        difficulty=str(quiz_dict.get("difficulty", "medium"))[:32],
                        source_file=quiz_dict.get("source_file"),
                        questions_json=questions_json,
                        created_at=created_at,
                    )
                )
            else:
                existing.title = str(quiz_dict.get("title", "Quiz"))[:300]
                existing.questions_json = questions_json

            old_ids = session.scalars(
                select(QuizRow.quiz_id)
                .order_by(QuizRow.created_at.desc())
                .offset(MAX_QUIZZES)
            ).all()
            if old_ids:
                session.execute(delete(QuizRow).where(QuizRow.quiz_id.in_(old_ids)))
            session.commit()

    def get_quiz(self, quiz_id: str) -> dict[str, Any] | None:
        with self._session() as session:
            row = session.get(QuizRow, quiz_id)
            if row is None:
                return None
            return {
                "quiz_id": row.quiz_id,
                "title": row.title,
                "topic": row.topic,
                "difficulty": row.difficulty,
                "source_file": row.source_file,
                "created_at": row.created_at,
                "questions": json.loads(row.questions_json),
            }

    def record_attempt(self, attempt: dict[str, Any]) -> None:
        attempt_id = str(attempt["attempt_id"])
        completed_at = _iso_or_now(attempt.get("completed_at"))
        with self._session() as session:
            if session.get(QuizAttemptRow, attempt_id) is None:
                session.add(
                    QuizAttemptRow(
                        attempt_id=attempt_id,
                        quiz_id=str(attempt.get("quiz_id", "")),
                        title=str(attempt.get("title", "Quiz"))[:300],
                        topic=str(attempt.get("topic", ""))[:300],
                        difficulty=str(attempt.get("difficulty", "medium"))[:32],
                        source_file=attempt.get("source_file"),
                        score=int(attempt.get("score", 0)),
                        total=int(attempt.get("total", 0)),
                        accuracy_pct=float(attempt.get("accuracy_pct", 0.0)),
                        grade_label=str(attempt.get("grade_label", "Needs Review"))[:64],
                        duration_seconds=float(attempt.get("duration_seconds", 0.0)),
                        avg_seconds_per_question=float(
                            attempt.get("avg_seconds_per_question", 0.0)
                        ),
                        topic_breakdown_json=json.dumps(
                            attempt.get("topic_breakdown", [])
                        ),
                        source_breakdown_json=json.dumps(
                            attempt.get("source_breakdown", [])
                        ),
                        weak_topics_json=json.dumps(attempt.get("weak_topics", [])),
                        completed_at=completed_at,
                    )
                )
            old_ids = session.scalars(
                select(QuizAttemptRow.attempt_id)
                .order_by(QuizAttemptRow.completed_at.desc())
                .offset(MAX_ATTEMPTS)
            ).all()
            if old_ids:
                session.execute(
                    delete(QuizAttemptRow).where(QuizAttemptRow.attempt_id.in_(old_ids))
                )
            session.commit()

    def list_attempts(self, limit: int = MAX_ATTEMPTS) -> list[dict[str, Any]]:
        with self._session() as session:
            rows = session.scalars(
                select(QuizAttemptRow)
                .order_by(QuizAttemptRow.completed_at.desc())
                .limit(limit)
            ).all()
            rows.reverse()
            return [
                {
                    "attempt_id": r.attempt_id,
                    "quiz_id": r.quiz_id,
                    "title": r.title,
                    "topic": r.topic,
                    "difficulty": r.difficulty,
                    "source_file": r.source_file,
                    "completed_at": r.completed_at,
                    "score": r.score,
                    "total": r.total,
                    "accuracy_pct": r.accuracy_pct,
                    "grade_label": r.grade_label,
                    "duration_seconds": r.duration_seconds,
                    "avg_seconds_per_question": r.avg_seconds_per_question,
                    "topic_breakdown": json.loads(r.topic_breakdown_json),
                    "source_breakdown": json.loads(r.source_breakdown_json),
                    "weak_topics": json.loads(r.weak_topics_json),
                }
                for r in rows
            ]

    def clear_attempts(self) -> None:
        with self._session() as session:
            session.execute(delete(QuizAttemptRow))
            session.commit()

    def import_legacy_quiz_json(self, legacy_path: Path | None) -> int:
        """One-time migration of legacy .quiz_history.json into the database."""
        if legacy_path is None or not legacy_path.is_file():
            return 0
        with self._session() as session:
            has_quiz = session.scalar(select(QuizRow.quiz_id).limit(1)) is not None
            has_attempt = (
                session.scalar(select(QuizAttemptRow.attempt_id).limit(1)) is not None
            )
        if has_quiz or has_attempt:
            return 0

        try:
            raw = json.loads(legacy_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return 0

        imported = 0
        for item in raw.get("quizzes", []):
            if isinstance(item, dict) and item.get("quiz_id") and item.get("questions"):
                self.save_quiz(item)
                imported += 1
        for attempt in raw.get("attempts", []):
            if isinstance(attempt, dict) and attempt.get("attempt_id"):
                self.record_attempt(attempt)
                imported += 1
        return imported
