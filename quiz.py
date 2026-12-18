"""Grounded quiz generator, grading engine, and persistent study statistics."""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.llms.llm import LLM
from qdrant_client import QdrantClient

import rag

Difficulty = Literal["easy", "medium", "hard"]

MAX_STORED_QUIZZES = 40
MAX_STORED_ATTEMPTS = 100
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_OPTION_PREFIX_RE = re.compile(r"^[A-Da-d][\).:\-]\s+")


@dataclass(frozen=True)
class QuizQuestion:
    id: str
    question: str
    options: tuple[str, ...]
    correct_index: int
    explanation: str
    topic_tag: str
    source_file: str
    page_label: str | None = None

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "question": self.question,
            "options": list(self.options),
            "topic_tag": self.topic_tag,
            "source_file": self.source_file,
            "page_label": self.page_label,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "question": self.question,
            "options": list(self.options),
            "correct_index": self.correct_index,
            "explanation": self.explanation,
            "topic_tag": self.topic_tag,
            "source_file": self.source_file,
            "page_label": self.page_label,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QuizQuestion":
        return cls(
            id=str(data["id"]),
            question=str(data["question"]),
            options=tuple(str(opt) for opt in data["options"]),
            correct_index=int(data["correct_index"]),
            explanation=str(data.get("explanation", "")),
            topic_tag=str(data.get("topic_tag", "General")),
            source_file=str(data.get("source_file", "course notes")),
            page_label=(
                str(data["page_label"]) if data.get("page_label") is not None else None
            ),
        )


@dataclass(frozen=True)
class GeneratedQuiz:
    quiz_id: str
    title: str
    topic: str
    difficulty: Difficulty
    source_file: str | None
    created_at: str
    questions: tuple[QuizQuestion, ...]

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "quiz_id": self.quiz_id,
            "title": self.title,
            "topic": self.topic,
            "difficulty": self.difficulty,
            "source_file": self.source_file,
            "created_at": self.created_at,
            "questions": [q.to_public_dict() for q in self.questions],
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "quiz_id": self.quiz_id,
            "title": self.title,
            "topic": self.topic,
            "difficulty": self.difficulty,
            "source_file": self.source_file,
            "created_at": self.created_at,
            "questions": [q.to_dict() for q in self.questions],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GeneratedQuiz":
        return cls(
            quiz_id=str(data["quiz_id"]),
            title=str(data["title"]),
            topic=str(data.get("topic", "")),
            difficulty=data.get("difficulty", "medium"),
            source_file=data.get("source_file"),
            created_at=str(data.get("created_at", "")),
            questions=tuple(QuizQuestion.from_dict(q) for q in data["questions"]),
        )


@dataclass
class QuizHistoryStore:
    """Thread-safe/database-backed store for generated quizzes and attempt stats."""

    path: Path | None = None
    db: Any = None
    quizzes: dict[str, GeneratedQuiz] = field(default_factory=dict)
    attempts: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.db is not None:
            if self.path is not None and self.path.is_file():
                self.db.import_legacy_quiz_json(self.path)
            return
        if self.path is not None and self.path.is_file():
            self._load()

    def _load(self) -> None:
        if self.path is None or not self.path.is_file():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        for item in raw.get("quizzes", []):
            try:
                quiz = GeneratedQuiz.from_dict(item)
                self.quizzes[quiz.quiz_id] = quiz
            except (KeyError, TypeError, ValueError):
                continue
        attempts = raw.get("attempts", [])
        if isinstance(attempts, list):
            self.attempts = [a for a in attempts if isinstance(a, dict)]

    def _save(self) -> None:
        if self.path is None or self.db is not None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "quizzes": [q.to_dict() for q in list(self.quizzes.values())[-MAX_STORED_QUIZZES:]],
            "attempts": self.attempts[-MAX_STORED_ATTEMPTS:],
        }
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def save_quiz(self, quiz: GeneratedQuiz) -> None:
        if self.db is not None:
            self.db.save_quiz(quiz.to_dict())
            return
        while len(self.quizzes) >= MAX_STORED_QUIZZES:
            oldest = next(iter(self.quizzes))
            self.quizzes.pop(oldest, None)
        self.quizzes[quiz.quiz_id] = quiz
        self._save()

    def get_quiz(self, quiz_id: str) -> GeneratedQuiz | None:
        if self.db is not None:
            raw = self.db.get_quiz(quiz_id)
            return GeneratedQuiz.from_dict(raw) if raw is not None else None
        return self.quizzes.get(quiz_id)

    def record_attempt(self, attempt: dict[str, Any]) -> None:
        if self.db is not None:
            self.db.record_attempt(attempt)
            return
        self.attempts.append(attempt)
        if len(self.attempts) > MAX_STORED_ATTEMPTS:
            self.attempts = self.attempts[-MAX_STORED_ATTEMPTS:]
        self._save()

    def clear_attempts(self) -> None:
        if self.db is not None:
            self.db.clear_attempts()
            return
        self.attempts.clear()
        self._save()

    def get_aggregate_stats(self) -> dict[str, Any]:
        attempts = self.db.list_attempts(MAX_STORED_ATTEMPTS) if self.db is not None else self.attempts
        return compute_aggregate_stats(attempts)


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    fence_match = _JSON_FENCE_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    raise ValueError("Model response did not contain valid quiz JSON.")


def _normalize_option(option: Any) -> str:
    cleaned = str(option).strip()
    return _OPTION_PREFIX_RE.sub("", cleaned).strip()


def _parse_quiz_payload(
    raw_text: str,
    *,
    topic: str,
    difficulty: Difficulty,
    source_file: str | None,
    expected_count: int,
    fallback_sources: list[tuple[str, str | None]],
) -> GeneratedQuiz:
    data = _extract_json_object(raw_text)
    raw_questions = data.get("questions")
    if not isinstance(raw_questions, list) or not raw_questions:
        raise ValueError("Generated quiz returned no questions.")

    default_file, default_page = (
        fallback_sources[0] if fallback_sources else (source_file or "course notes", None)
    )
    questions: list[QuizQuestion] = []
    for idx, item in enumerate(raw_questions[:expected_count], start=1):
        if not isinstance(item, dict):
            continue
        q_text = str(item.get("question", "")).strip()
        raw_opts = item.get("options")
        if not q_text or not isinstance(raw_opts, list) or len(raw_opts) < 4:
            continue
        options = tuple(_normalize_option(opt) for opt in raw_opts[:4])
        if any(not opt for opt in options):
            continue
        try:
            correct_idx = int(item.get("correct_index", 0))
        except (TypeError, ValueError):
            correct_idx = 0
        if not 0 <= correct_idx < 4:
            correct_idx = 0

        q_source = str(item.get("source_file") or default_file).strip()
        raw_page = item.get("page_label")
        page_label = (
            str(raw_page).strip()
            if raw_page not in (None, "", "null", "None")
            else default_page
        )
        questions.append(
            QuizQuestion(
                id=f"q{idx}",
                question=q_text,
                options=options,
                correct_index=correct_idx,
                explanation=str(item.get("explanation", "")).strip()
                or "Verified from your indexed course notes.",
                topic_tag=str(item.get("topic_tag") or topic or "Course Concepts").strip(),
                source_file=q_source,
                page_label=page_label,
            )
        )

    if not questions:
        raise ValueError("Could not parse any valid 4-option questions from generated output.")

    title = str(data.get("title") or "").strip()
    if not title:
        title = f"{topic.strip()} Quiz" if topic.strip() else "Course Notes Review Quiz"

    return GeneratedQuiz(
        quiz_id=uuid.uuid4().hex[:16],
        title=title,
        topic=topic.strip() or "All indexed topics",
        difficulty=difficulty,
        source_file=source_file,
        created_at=datetime.now(timezone.utc).isoformat(),
        questions=tuple(questions),
    )


def _scroll_file_passages(
    client: QdrantClient,
    collection_name: str,
    target_filename: str,
    limit: int,
) -> list[tuple[str, str | None, str]]:
    """Fallback scroll to collect passages from a specific file when top-k search misses them."""
    results: list[tuple[str, str | None, str]] = []
    target_lower = Path(target_filename).name.lower()
    offset: Any = None
    while len(results) < limit:
        points, next_offset = client.scroll(
            collection_name=collection_name,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for pt in points:
            payload = pt.payload or {}
            fname = str(payload.get("file_name") or payload.get("file_path") or "").strip()
            if Path(fname).name.lower() != target_lower:
                continue
            raw_node = payload.get("_node_content")
            snippet = ""
            if isinstance(raw_node, str):
                try:
                    snippet = str(json.loads(raw_node).get("text", "")).strip()
                except json.JSONDecodeError:
                    snippet = ""
            if not snippet:
                snippet = str(payload.get("text") or "").strip()
            if not snippet:
                continue
            raw_page = payload.get("page_label")
            page = str(raw_page) if raw_page is not None else None
            results.append((fname or target_filename, page, snippet))
            if len(results) >= limit:
                break
        if next_offset is None:
            break
        offset = next_offset
    return results


def _retrieve_quiz_context(
    config: rag.RagConfig,
    *,
    topic: str,
    num_questions: int,
    source_file: str | None,
    client: QdrantClient,
    llm: LLM | None = None,
    embed_model: BaseEmbedding | None = None,
) -> tuple[str, list[tuple[str, str | None]], LLM]:
    active_names: set[str] | None = None
    if config.data_dir.exists():
        try:
            active_names = {p.name.lower() for p in rag.discover_files(config.data_dir)}
        except ValueError:
            active_names = set()

    if active_names is not None and not active_names:
        raise ValueError("No documents found in data/. Upload and index a file first.")

    if active_names is not None and source_file:
        if Path(source_file).name.lower() not in active_names:
            raise ValueError(
                f"File '{source_file}' is no longer in your workspace."
            )

    index = rag.load_index(config, client=client, llm=llm, embed_model=embed_model)
    desired_passages = max(6, num_questions * 2)
    top_k = max(24, num_questions * 5) if (source_file or active_names) else desired_passages
    retriever = index.as_retriever(similarity_top_k=top_k)

    search_query = (
        topic.strip()
        or (f"Key concepts and definitions from {source_file}" if source_file else "")
        or "Key definitions, formulas, examples, and core concepts across the course notes"
    )
    nodes = retriever.retrieve(search_query)

    passages: list[tuple[str, str | None, str]] = []
    seen_texts: set[str] = set()
    normalized_filter = source_file.replace("\\", "/").lower() if source_file else None
    for node_with_score in nodes:
        meta = node_with_score.node.metadata or {}
        file_name = str(meta.get("file_name") or meta.get("file_path") or "unknown")
        base_lower = Path(file_name).name.lower()
        if active_names is not None and base_lower not in active_names:
            continue
        if normalized_filter and base_lower != Path(normalized_filter).name.lower():
            continue
        text = node_with_score.node.get_content().strip()
        if not text or text in seen_texts:
            continue
        seen_texts.add(text)
        page = str(meta["page_label"]) if meta.get("page_label") is not None else None
        passages.append((file_name, page, text))

    if len(passages) < desired_passages:
        target_names = (
            [source_file]
            if source_file
            else sorted(active_names) if active_names is not None else []
        )
        for target_name in target_names:
            for fname, page, text in _scroll_file_passages(
                client,
                config.qdrant_collection,
                target_name,
                desired_passages - len(passages),
            ):
                if text not in seen_texts:
                    seen_texts.add(text)
                    passages.append((fname, page, text))
                if len(passages) >= desired_passages:
                    break
            if len(passages) >= desired_passages:
                break

    if not passages:
        if source_file:
            raise ValueError(
                f"No indexed passages matched '{source_file}' in Qdrant. "
                "Click Update Index after uploading the file."
            )
        raise ValueError(
            "No indexed passages found for your current documents. "
            "Click Update Index to index your uploaded files."
        )

    context_blocks: list[str] = []
    source_refs: list[tuple[str, str | None]] = []
    for idx, (file_name, page, snippet) in enumerate(passages[:desired_passages], start=1):
        source_refs.append((file_name, page))
        header = f"[Passage {idx} | file={file_name}" + (f" | page={page}]" if page else "]")
        context_blocks.append(f"{header}\n{snippet[:1400]}")

    active_llm = llm or rag.configure_models(config, llm=llm, embed_model=embed_model)[0]
    return "\n\n".join(context_blocks), source_refs, active_llm


def generate_quiz(
    config: rag.RagConfig,
    *,
    topic: str = "",
    num_questions: int = 5,
    difficulty: Difficulty = "medium",
    source_file: str | None = None,
    client: QdrantClient | None = None,
    llm: LLM | None = None,
    embed_model: BaseEmbedding | None = None,
) -> GeneratedQuiz:
    """Generate a multiple-choice quiz strictly grounded in Qdrant course notes."""
    count = max(3, min(15, int(num_questions)))
    with rag._resolve_client(config, client) as qdrant:
        context, source_refs, active_llm = _retrieve_quiz_context(
            config,
            topic=topic,
            num_questions=count,
            source_file=source_file,
            client=qdrant,
            llm=llm,
            embed_model=embed_model,
        )

    difficulty_guidance = {
        "easy": "Focus on foundational definitions, direct recall, and clear examples.",
        "medium": "Test conceptual understanding, equations, and applying rules to examples.",
        "hard": "Test multi-step reasoning, subtle edge cases, and distinctions between concepts.",
    }[difficulty]

    topic_line = topic.strip() or "Core concepts from the provided passages"
    prompt = (
        "You are Canova, an expert ASTU Study Companion quiz author.\n"
        f"Create a {count}-question multiple-choice quiz at '{difficulty}' difficulty.\n"
        f"Focus topic: {topic_line}\n"
        f"Difficulty guidance: {difficulty_guidance}\n\n"
        "STRICT RULES:\n"
        "1. Base every question, option, and explanation ONLY on the course passages below.\n"
        "2. Each question MUST have exactly 4 distinct options and 1 unambiguously correct answer.\n"
        "3. Wrap mathematical formulas cleanly in inline $...$ LaTeX (no stray unclosed $ signs).\n"
        "4. Include the exact `source_file`, `page_label` (or null), and a short `topic_tag` for each question.\n"
        "5. Return ONLY valid JSON matching this schema with no extra prose:\n"
        "{\n"
        '  "title": "Short descriptive quiz title",\n'
        '  "questions": [\n'
        "    {\n"
        '      "question": "Question text",\n'
        '      "options": ["Option A", "Option B", "Option C", "Option D"],\n'
        '      "correct_index": 0,\n'
        '      "explanation": "Concise grounded explanation citing the concept.",\n'
        '      "topic_tag": "Short subtopic",\n'
        '      "source_file": "exact file name from passage header",\n'
        '      "page_label": "page string or null"\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        f"COURSE PASSAGES:\n{context}\n"
    )

    completion = active_llm.complete(prompt)
    return _parse_quiz_payload(
        str(completion),
        topic=topic,
        difficulty=difficulty,
        source_file=source_file,
        expected_count=count,
        fallback_sources=source_refs,
    )


def _grade_label(accuracy_pct: float) -> str:
    if accuracy_pct >= 90:
        return "Mastered"
    if accuracy_pct >= 75:
        return "Strong"
    if accuracy_pct >= 55:
        return "Developing"
    return "Needs Review"


def grade_quiz(
    quiz: GeneratedQuiz,
    answers: dict[str, int],
    *,
    duration_seconds: float = 0.0,
) -> dict[str, Any]:
    """Grade user answers against a GeneratedQuiz and compute detailed per-topic & overall stats."""
    total = len(quiz.questions)
    correct_count = 0
    topic_stats: dict[str, list[int]] = {}
    source_stats: dict[str, list[int]] = {}
    question_results: list[dict[str, Any]] = []

    for q in quiz.questions:
        raw_selected = answers.get(q.id)
        selected_index = int(raw_selected) if isinstance(raw_selected, int) and 0 <= raw_selected < 4 else None
        is_correct = selected_index == q.correct_index
        if is_correct:
            correct_count += 1

        t_bucket = topic_stats.setdefault(q.topic_tag, [0, 0])
        t_bucket[1] += 1
        if is_correct:
            t_bucket[0] += 1

        s_bucket = source_stats.setdefault(q.source_file, [0, 0])
        s_bucket[1] += 1
        if is_correct:
            s_bucket[0] += 1

        question_results.append(
            {
                "id": q.id,
                "question": q.question,
                "options": list(q.options),
                "selected_index": selected_index,
                "correct_index": q.correct_index,
                "is_correct": is_correct,
                "explanation": q.explanation,
                "topic_tag": q.topic_tag,
                "source_file": q.source_file,
                "page_label": q.page_label,
            }
        )

    accuracy_pct = round((correct_count / total) * 100, 1) if total > 0 else 0.0
    clean_duration = max(0.0, round(float(duration_seconds), 1))
    avg_seconds = round(clean_duration / total, 1) if total > 0 else 0.0

    topic_breakdown = [
        {
            "topic_tag": tag,
            "correct": hits,
            "total": q_total,
            "accuracy_pct": round((hits / q_total) * 100, 1),
        }
        for tag, (hits, q_total) in topic_stats.items()
    ]
    source_breakdown = [
        {
            "source_file": fname,
            "correct": hits,
            "total": q_total,
            "accuracy_pct": round((hits / q_total) * 100, 1),
        }
        for fname, (hits, q_total) in source_stats.items()
    ]
    weak_topics = [item["topic_tag"] for item in topic_breakdown if item["accuracy_pct"] < 70.0]

    attempt = {
        "attempt_id": uuid.uuid4().hex[:12],
        "quiz_id": quiz.quiz_id,
        "title": quiz.title,
        "topic": quiz.topic,
        "difficulty": quiz.difficulty,
        "source_file": quiz.source_file,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "score": correct_count,
        "total": total,
        "accuracy_pct": accuracy_pct,
        "grade_label": _grade_label(accuracy_pct),
        "duration_seconds": clean_duration,
        "avg_seconds_per_question": avg_seconds,
        "topic_breakdown": topic_breakdown,
        "source_breakdown": source_breakdown,
        "weak_topics": weak_topics,
    }
    return {
        "attempt": attempt,
        "question_results": question_results,
    }


def compute_aggregate_stats(attempts: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate cumulative study performance across all recorded quiz attempts."""
    if not attempts:
        return {
            "total_quizzes": 0,
            "total_questions_answered": 0,
            "total_correct": 0,
            "overall_accuracy_pct": 0.0,
            "best_score_pct": 0.0,
            "avg_duration_seconds": 0.0,
            "passing_streak": 0,
            "topic_mastery": [],
            "recent_attempts": [],
        }

    total_quizzes = len(attempts)
    total_questions = sum(int(a.get("total", 0)) for a in attempts)
    total_correct = sum(int(a.get("score", 0)) for a in attempts)
    overall_accuracy = (
        round((total_correct / total_questions) * 100, 1) if total_questions > 0 else 0.0
    )
    best_score = max(float(a.get("accuracy_pct", 0.0)) for a in attempts)
    avg_duration = round(
        sum(float(a.get("duration_seconds", 0.0)) for a in attempts) / total_quizzes,
        1,
    )

    streak = 0
    for attempt in reversed(attempts):
        if float(attempt.get("accuracy_pct", 0.0)) >= 70.0:
            streak += 1
        else:
            break

    topic_totals: dict[str, list[int]] = {}
    for attempt in attempts:
        for t in attempt.get("topic_breakdown", []):
            tag = str(t.get("topic_tag", "General"))
            bucket = topic_totals.setdefault(tag, [0, 0])
            bucket[0] += int(t.get("correct", 0))
            bucket[1] += int(t.get("total", 0))

    topic_mastery = sorted(
        [
            {
                "topic_tag": tag,
                "correct": hits,
                "total": q_total,
                "accuracy_pct": round((hits / q_total) * 100, 1) if q_total > 0 else 0.0,
            }
            for tag, (hits, q_total) in topic_totals.items()
        ],
        key=lambda item: (item["accuracy_pct"], -item["total"]),
    )

    recent_attempts = [
        {
            "attempt_id": a.get("attempt_id"),
            "quiz_id": a.get("quiz_id"),
            "title": a.get("title"),
            "difficulty": a.get("difficulty"),
            "score": a.get("score"),
            "total": a.get("total"),
            "accuracy_pct": a.get("accuracy_pct"),
            "duration_seconds": a.get("duration_seconds"),
            "completed_at": a.get("completed_at"),
        }
        for a in attempts[-12:]
    ]

    return {
        "total_quizzes": total_quizzes,
        "total_questions_answered": total_questions,
        "total_correct": total_correct,
        "overall_accuracy_pct": overall_accuracy,
        "best_score_pct": round(best_score, 1),
        "avg_duration_seconds": avg_duration,
        "passing_streak": streak,
        "topic_mastery": topic_mastery,
        "recent_attempts": recent_attempts,
    }
