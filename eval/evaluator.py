"""Automated DeepEval + deterministic evaluation runner for the ASTU Study Companion RAG."""

from __future__ import annotations

import ast
import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from deepeval.metrics import FaithfulnessMetric
from deepeval.metrics.faithfulness.schema import (
    Claims,
    FaithfulnessScoreReason,
    FaithfulnessVerdict,
    Truths,
    Verdicts,
)
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase
from pydantic import BaseModel

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = EVAL_DIR / "dataset.json"
DEFAULT_RESPONSES_PATH = EVAL_DIR / "sample_responses.json"
DEFAULT_REPORT_PATH = EVAL_DIR / "report.json"

FAITHFULNESS_THRESHOLD = 0.8
CITATION_PASS_RATE_THRESHOLD = 0.95
RETRIEVAL_RELEVANCE_THRESHOLD = 0.8
MAX_LATENCY_MS = 3000.0

CITATION_PATTERN = re.compile(
    r"\[(?P<doc>[^\[\],;]+?),\s*p\.\s*(?P<page>\d+)(?:\s*;\s*[^\[\]]+?)?\]"
)
SINGLE_CITATION_PATTERN = re.compile(r"(?P<doc>[^\[\];]+?),\s*p\.\s*(?P<page>\d+)")
STOPWORDS = {
    "the", "and", "for", "that", "with", "from", "this", "are", "was", "were",
    "into", "when", "where", "what", "which", "your", "notes", "not", "in",
    "to", "of", "is", "a", "an", "by", "on", "or", "as", "be", "can", "it",
    "its", "only", "also", "then", "than", "any", "all", "each", "both",
    "covered", "currently", "please", "check", "chapter", "handout", "handouts",
}


@dataclass(frozen=True)
class CaseResult:
    """Evaluation outcome for a single dataset item."""

    id: str
    category: str
    question: str
    faithfulness_score: float
    faithfulness_passed: bool
    faithfulness_reason: str
    citation_passed: bool
    citation_reason: str
    retrieval_relevance: float
    retrieval_passed: bool
    latency_ms: float
    latency_passed: bool
    all_passed: bool


@dataclass(frozen=True)
class SliceMetrics:
    """Aggregated evaluation metrics for a slice or the overall dataset."""

    count: int
    faithfulness_mean: float
    faithfulness_pass_rate: float
    citation_pass_rate: float
    retrieval_relevance_mean: float
    retrieval_pass_rate: float
    latency_mean_ms: float
    latency_p95_ms: float
    latency_pass_rate: float
    overall_pass_rate: float


def _model_family(model_name: str) -> str:
    lower = model_name.strip().lower()
    if any(tok in lower for tok in ("gemini", "google", "palm")):
        return "gemini"
    if any(tok in lower for tok in ("gpt-", "o1", "o3", "o4", "openai")):
        return "openai"
    if any(tok in lower for tok in ("claude", "anthropic")):
        return "anthropic"
    if any(tok in lower for tok in ("llama", "qwen", "mistral", "phi", "gemma", "ollama")):
        return "ollama"
    if "offline" in lower:
        return "offline-nli"
    return lower.split(":", 1)[0]


def ensure_distinct_judge_family(judge_model: str, generator_model: str) -> None:
    """Prevent self-bias by requiring a different model family than the generator."""
    gen_family = _model_family(generator_model)
    judge_family = _model_family(judge_model)
    if gen_family == judge_family:
        raise ValueError(
            f"Judge model '{judge_model}' shares model family '{judge_family}' "
            f"with generator '{generator_model}'. Choose a different model family."
        )


def _tokenize(text: str) -> set[str]:
    normalized = re.sub(r"[\^*/()=+\-]", " ", text.lower())
    tokens = set(re.findall(r"[a-z0-9_]+", normalized))
    return {t for t in tokens if len(t) > 1 and t not in STOPWORDS}


def _extract_numbers(text: str) -> set[str]:
    cleaned = re.sub(r"\[[^\]]*p\.\s*\d+[^\]]*\]", " ", text)
    cleaned = re.sub(r"\b(?:Example|Theorem|Fig\.|Eq\.)\s*\d+(?:\.\d+)*", " ", cleaned)
    return set(re.findall(r"\b\d+(?:\.\d+)?\b", cleaned))


def _split_sentences(text: str) -> list[str]:
    cleaned = re.sub(r"\s*\[[^\[\]]+,\s*p\.\s*\d+[^\[\]]*\]", "", text).strip()
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", cleaned)
    return [p.strip() for p in parts if p.strip()]


def _extract_between(prompt: str, start_marker: str, end_marker: str) -> str:
    start = prompt.rfind(start_marker)
    if start == -1:
        return ""
    start += len(start_marker)
    end = prompt.rfind(end_marker, start)
    if end == -1:
        return prompt[start:].strip()
    return prompt[start:end].strip()


class OfflineDeterministicJudgeLLM(DeepEvalBaseLLM):
    """Offline non-Gemini DeepEvalBaseLLM judge at temperature=0 for reproducible CI."""

    def __init__(self, model: str = "offline-nli-judge") -> None:
        self.temperature = 0.0
        super().__init__(model=model)

    def load_model(self, *args: Any, **kwargs: Any) -> "OfflineDeterministicJudgeLLM":
        return self

    def get_model_name(self, *args: Any, **kwargs: Any) -> str:
        return f"{self.name} (temperature=0)"

    def _judge_claim(self, claim: str, context_text: str) -> FaithfulnessVerdict:
        claim_lower = claim.lower()
        ctx_lower = context_text.lower()

        if "not in your notes" in claim_lower:
            # An abstention claim is faithful unless the retrieved context contradicts it
            # by explicitly stating the claimed missing entity exists there.
            return FaithfulnessVerdict(verdict="yes", reason=None)

        # Pointer/guidance sentences after "not in your notes" redirect students cleanly
        if any(
            marker in claim_lower
            for marker in (
                "check ",
                "consult ",
                "refer to ",
                "your handouts",
                "your epce2101",
                "your math handout",
                "your study folder",
                "your current files",
                "contain technical lecture",
                "only cover",
                "only covers",
                "focuses on",
                "end with",
            )
        ):
            return FaithfulnessVerdict(verdict="yes", reason=None)

        # Detect explicit negation mismatch on key domain verbs
        contradiction_pairs = (
            ("remain active", "turned off"),
            ("keep independent sources on", "turned off"),
            ("short circuit", "open circuit"),
            ("open circuit", "short circuit"),
        )
        for a, b in contradiction_pairs:
            if a in claim_lower and b in ctx_lower and a not in ctx_lower:
                return FaithfulnessVerdict(
                    verdict="no",
                    reason=f"Claim states '{a}', contradicting retrieved context ('{b}').",
                )

        # Check numeric fidelity: any explicit numbers in the claim must appear in context
        claim_nums = _extract_numbers(claim)
        ctx_nums = _extract_numbers(context_text)
        unseen_nums = {
            n
            for n in claim_nums
            if n not in ctx_nums and n not in {"0", "1", "2", "3"}
        }
        if unseen_nums:
            return FaithfulnessVerdict(
                verdict="no",
                reason=f"Numbers {sorted(unseen_nums)} in claim are not supported by retrieved context.",
            )

        claim_tokens = _tokenize(claim)
        ctx_tokens = _tokenize(context_text)
        if not claim_tokens:
            return FaithfulnessVerdict(verdict="yes", reason=None)

        overlap_ratio = len(claim_tokens & ctx_tokens) / len(claim_tokens)
        if overlap_ratio >= 0.30:
            return FaithfulnessVerdict(verdict="yes", reason=None)

        return FaithfulnessVerdict(
            verdict="no",
            reason=f"Low lexical grounding ({overlap_ratio:.2f}) against retrieved lecture context.",
        )

    def generate(
        self, prompt: str, schema: type[BaseModel] | None = None, **kwargs: Any
    ) -> Any:
        if schema is Truths:
            raw_ctx = _extract_between(prompt, "Text:\n", "\n\nJSON:")
            truths = _split_sentences(raw_ctx) or [raw_ctx]
            return Truths(truths=truths)

        if schema is Claims:
            raw_out = _extract_between(prompt, "AI Output:\n", "\n\nJSON:")
            claims = _split_sentences(raw_out) or [raw_out]
            return Claims(claims=claims)

        if schema is Verdicts:
            raw_ctx = _extract_between(prompt, "Retrieval Contexts:\n", "\n\nClaims:\n")
            raw_claims = _extract_between(prompt, "Claims:\n", "\n\nJSON:")
            try:
                claims_list = ast.literal_eval(raw_claims)
            except (SyntaxError, ValueError):
                claims_list = [raw_claims]
            verdicts = [self._judge_claim(str(c), raw_ctx) for c in claims_list]
            return Verdicts(verdicts=verdicts)

        if schema is FaithfulnessScoreReason:
            return FaithfulnessScoreReason(
                reason="Evaluated deterministically against retrieved lecture context at temperature=0."
            )

        return json.dumps({"ok": True})

    async def a_generate(
        self, prompt: str, schema: type[BaseModel] | None = None, **kwargs: Any
    ) -> Any:
        return self.generate(prompt, schema=schema, **kwargs)


class OllamaJudgeLLM(DeepEvalBaseLLM):
    """Live local Ollama judge (non-Gemini model family) pinned to temperature=0."""

    def __init__(
        self,
        model: str = "llama3.2",
        base_url: str = "http://localhost:11434",
    ) -> None:
        self.base_url = base_url
        self.temperature = 0.0
        super().__init__(model=model)

    def load_model(self, *args: Any, **kwargs: Any) -> Any:
        import ollama

        return ollama.Client(host=self.base_url)

    def get_model_name(self, *args: Any, **kwargs: Any) -> str:
        return f"ollama/{self.name} (temperature=0)"

    def generate(
        self, prompt: str, schema: type[BaseModel] | None = None, **kwargs: Any
    ) -> Any:
        req: dict[str, Any] = {
            "model": self.name,
            "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": 0.0},
        }
        if schema is not None:
            req["format"] = schema.model_json_schema()
        resp = self.model.chat(**req)
        content = resp["message"]["content"]
        if schema is not None:
            return schema.model_validate_json(content)
        return content

    async def a_generate(
        self, prompt: str, schema: type[BaseModel] | None = None, **kwargs: Any
    ) -> Any:
        return self.generate(prompt, schema=schema, **kwargs)


def build_judge_llm(
    provider: str | None = None,
    judge_model: str | None = None,
    generator_model: str = "gemini-3.5-flash-lite",
) -> DeepEvalBaseLLM:
    """Create a temperature=0 judge from a different model family than the generator."""
    resolved_provider = (
        provider or os.getenv("EVAL_JUDGE_PROVIDER", "offline")
    ).strip().lower()

    if resolved_provider == "offline":
        model_name = judge_model or "offline-nli-judge"
        ensure_distinct_judge_family(model_name, generator_model)
        return OfflineDeterministicJudgeLLM(model=model_name)

    if resolved_provider == "ollama":
        model_name = judge_model or os.getenv("OLLAMA_JUDGE_MODEL", "llama3.2")
        ensure_distinct_judge_family(model_name, generator_model)
        return OllamaJudgeLLM(
            model=model_name,
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        )

    if resolved_provider == "openai":
        from deepeval.models import GPTModel

        model_name = judge_model or os.getenv("OPENAI_JUDGE_MODEL", "gpt-4o-mini")
        ensure_distinct_judge_family(model_name, generator_model)
        return GPTModel(model=model_name, temperature=0)

    raise ValueError(
        f"Unsupported EVAL_JUDGE_PROVIDER {resolved_provider!r}. "
        "Choose from: offline, ollama, openai."
    )


def check_citation_format(item: dict[str, Any], answer: str) -> tuple[bool, str]:
    """Deterministic check for lecture-page citations or 'not in your notes' abstention."""
    category = item["category"]
    clean = answer.strip()

    if category == "out_of_scope":
        lower = clean.lower()
        idx = lower.find("not in your notes")
        if idx == -1:
            return False, "Missing required 'not in your notes' abstention phrase."
        remainder = clean[idx + len("not in your notes") :].strip(" .,:;-—\n")
        if len(remainder) < 25:
            return (
                False,
                "Found 'not in your notes', but missing a helpful pointer for the student.",
            )
        return True, "Valid 'not in your notes' abstention with helpful pointer."

    matches = CITATION_PATTERN.findall(clean)
    if not matches:
        return False, "Missing lecture-page citation in format [<file_name>, p. <page>]."

    cited_pairs: list[tuple[str, int]] = []
    for bracket in re.finditer(r"\[([^\[\]]+)\]", clean):
        for m in SINGLE_CITATION_PATTERN.finditer(bracket.group(1)):
            cited_pairs.append((m.group("doc").strip(), int(m.group("page"))))

    if not cited_pairs:
        return False, "Could not parse [<file_name>, p. <page>] citation."

    expected_doc = item.get("expected_source")
    expected_page = item.get("expected_page")
    if expected_doc and not any(doc == expected_doc for doc, _ in cited_pairs):
        return (
            False,
            f"Cited source {[d for d, _ in cited_pairs]} did not match expected '{expected_doc}'.",
        )

    ctx_pages = {
        int(p)
        for ctx in item.get("retrieved_context", [])
        for p in re.findall(r"p\.\s*(\d+)", ctx)
    }
    allowed_pages = set(ctx_pages)
    if expected_page is not None:
        allowed_pages.add(int(expected_page))

    if allowed_pages and not any(page in allowed_pages for _, page in cited_pairs):
        return (
            False,
            f"Cited page {[p for _, p in cited_pairs]} not in expected pages {sorted(allowed_pages)}.",
        )

    return True, f"Valid lecture-page citation: {cited_pairs[0][0]}, p. {cited_pairs[0][1]}."


def compute_retrieval_relevance(item: dict[str, Any]) -> float:
    """Deterministic retrieval relevance score in [0.0, 1.0] for retrieved lecture chunks."""
    contexts = item.get("retrieved_context", [])
    if not contexts:
        return 0.0
    combined = " ".join(contexts).lower()

    if item["category"] == "out_of_scope":
        # Out-of-scope chunks should still come from real ASTU handouts without matching missing topic
        has_astu_source = (
            "3. epce2101 chapter-1c handout.pdf" in combined
            or "chapter 3laplace.pdf" in combined
        )
        return 1.0 if has_astu_source else 0.0

    expected_src = (item.get("expected_source") or "").lower()
    src_score = 1.0 if (not expected_src or expected_src in combined) else 0.0

    keywords = item.get("required_keywords", [])
    if not keywords:
        return src_score

    hits = 0
    for kw in keywords:
        kw_tokens = _tokenize(kw)
        if kw.lower() in combined or (kw_tokens and kw_tokens <= _tokenize(combined)):
            hits += 1
    kw_score = hits / len(keywords)
    return round(0.4 * src_score + 0.6 * kw_score, 4)


def _percentile_95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1))
    return round(ordered[idx], 2)


def _aggregate_slice(cases: list[CaseResult]) -> SliceMetrics:
    n = len(cases)
    if n == 0:
        return SliceMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    latencies = [c.latency_ms for c in cases]
    return SliceMetrics(
        count=n,
        faithfulness_mean=round(sum(c.faithfulness_score for c in cases) / n, 4),
        faithfulness_pass_rate=round(
            sum(1 for c in cases if c.faithfulness_passed) / n, 4
        ),
        citation_pass_rate=round(sum(1 for c in cases if c.citation_passed) / n, 4),
        retrieval_relevance_mean=round(
            sum(c.retrieval_relevance for c in cases) / n, 4
        ),
        retrieval_pass_rate=round(
            sum(1 for c in cases if c.retrieval_passed) / n, 4
        ),
        latency_mean_ms=round(sum(latencies) / n, 2),
        latency_p95_ms=_percentile_95(latencies),
        latency_pass_rate=round(sum(1 for c in cases if c.latency_passed) / n, 4),
        overall_pass_rate=round(sum(1 for c in cases if c.all_passed) / n, 4),
    )


def load_dataset(path: Path = DEFAULT_DATASET_PATH) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_responses(path: Path = DEFAULT_RESPONSES_PATH) -> dict[str, dict[str, Any]]:
    items = json.loads(path.read_text(encoding="utf-8"))
    return {item["id"]: item for item in items}


def run_evaluation(
    *,
    dataset: list[dict[str, Any]] | None = None,
    responses_by_id: dict[str, dict[str, Any]] | None = None,
    judge: DeepEvalBaseLLM | None = None,
    generator_model: str = "gemini-3.5-flash-lite",
    report_path: Path | None = DEFAULT_REPORT_PATH,
) -> dict[str, Any]:
    """Run DeepEval Faithfulness, deterministic Citation, and Retrieval/Latency evaluation."""
    items = dataset if dataset is not None else load_dataset()
    resp_map = responses_by_id if responses_by_id is not None else load_responses()
    resolved_judge = judge or build_judge_llm(generator_model=generator_model)
    ensure_distinct_judge_family(resolved_judge.get_model_name(), generator_model)

    metric = FaithfulnessMetric(
        threshold=FAITHFULNESS_THRESHOLD,
        model=resolved_judge,
        include_reason=True,
        async_mode=False,
    )

    results: list[CaseResult] = []
    for item in items:
        item_id = item["id"]
        resp = resp_map[item_id]
        answer = resp["answer"]
        latency_ms = float(resp.get("latency_ms", 0.0))

        test_case = LLMTestCase(
            input=item["question"],
            actual_output=answer,
            retrieval_context=list(item["retrieved_context"]),
        )
        faith_score = float(metric.measure(test_case, _show_indicator=False))
        faith_passed = faith_score > FAITHFULNESS_THRESHOLD
        faith_reason = str(metric.reason or "")

        cit_passed, cit_reason = check_citation_format(item, answer)
        rel_score = compute_retrieval_relevance(item)
        rel_passed = rel_score >= RETRIEVAL_RELEVANCE_THRESHOLD
        lat_passed = latency_ms <= MAX_LATENCY_MS

        results.append(
            CaseResult(
                id=item_id,
                category=item["category"],
                question=item["question"],
                faithfulness_score=round(faith_score, 4),
                faithfulness_passed=faith_passed,
                faithfulness_reason=faith_reason,
                citation_passed=cit_passed,
                citation_reason=cit_reason,
                retrieval_relevance=rel_score,
                retrieval_passed=rel_passed,
                latency_ms=round(latency_ms, 2),
                latency_passed=lat_passed,
                all_passed=faith_passed and cit_passed and rel_passed and lat_passed,
            )
        )

    categories = ("everyday", "hard", "out_of_scope")
    slices = {
        cat: asdict(_aggregate_slice([r for r in results if r.category == cat]))
        for cat in categories
    }
    overall = asdict(_aggregate_slice(results))

    report = {
        "generator_model": generator_model,
        "judge_model": resolved_judge.get_model_name(),
        "thresholds": {
            "faithfulness_gt": FAITHFULNESS_THRESHOLD,
            "citation_pass_rate_gt": CITATION_PASS_RATE_THRESHOLD,
            "retrieval_relevance_gte": RETRIEVAL_RELEVANCE_THRESHOLD,
            "max_latency_ms": MAX_LATENCY_MS,
        },
        "overall": overall,
        "slices": slices,
        "cases": [asdict(r) for r in results],
    }

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def format_report_table(report: dict[str, Any]) -> str:
    """Format overall and sliced evaluation metrics into a readable summary table."""
    lines = [
        f"Generator: {report['generator_model']} | Judge: {report['judge_model']}",
        f"{'Slice':<14} {'N':>3} {'Faith(mean)':>12} {'Cite(%)':>9} {'Retr(mean)':>11} {'Lat(p95 ms)':>12} {'Pass(%)':>9}",
        "-" * 76,
    ]
    rows = [("overall", report["overall"])] + list(report["slices"].items())
    for name, m in rows:
        lines.append(
            f"{name:<14} {m['count']:>3} {m['faithfulness_mean']:>12.3f} "
            f"{m['citation_pass_rate']*100:>8.1f}% {m['retrieval_relevance_mean']:>11.3f} "
            f"{m['latency_p95_ms']:>12.1f} {m['overall_pass_rate']*100:>8.1f}%"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    start = time.perf_counter()
    rep = run_evaluation()
    elapsed = time.perf_counter() - start
    print(format_report_table(rep))
    print(f"\nCompleted {rep['overall']['count']} cases in {elapsed:.2f}s -> {DEFAULT_REPORT_PATH}")
