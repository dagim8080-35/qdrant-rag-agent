"""Full pytest + DeepEval evaluation suite for the ASTU Study Companion RAG app."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

EVAL_DIR = Path(__file__).resolve().parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import evaluator  # noqa: E402


def test_rubric_covers_scores_1_through_5() -> None:
    rubric_path = EVAL_DIR / "rubric.md"
    assert rubric_path.is_file()
    text = rubric_path.read_text(encoding="utf-8")
    for score in range(1, 6):
        assert f"Score {score}" in text
        assert "Concrete Example" in text
    assert "not in your notes" in text


def test_dataset_has_30_questions_and_balanced_slices() -> None:
    dataset = evaluator.load_dataset()
    assert len(dataset) == 30
    ids = [item["id"] for item in dataset]
    assert len(set(ids)) == 30

    counts = {
        cat: sum(1 for item in dataset if item["category"] == cat)
        for cat in ("everyday", "hard", "out_of_scope")
    }
    assert counts == {"everyday": 10, "hard": 10, "out_of_scope": 10}

    for item in dataset:
        assert item["question"].strip()
        assert item["retrieved_context"]
        if item["category"] in {"everyday", "hard"}:
            assert item["expected_source"] in {
                "3. EPCE2101 Chapter-1c Handout.pdf",
                "chapter 3Laplace.pdf",
            }
            assert isinstance(item["expected_page"], int)


def test_judge_enforces_different_model_family_and_zero_temp() -> None:
    with pytest.raises(ValueError, match="shares model family"):
        evaluator.ensure_distinct_judge_family(
            "gemini-2.5-pro", "gemini-3.5-flash-lite"
        )

    judge = evaluator.build_judge_llm(
        provider="offline", generator_model="gemini-3.5-flash-lite"
    )
    assert judge.temperature == 0.0
    assert "temperature=0" in judge.get_model_name()


def test_citation_format_checker_rules() -> None:
    in_scope = {
        "id": "T1",
        "category": "everyday",
        "expected_source": "chapter 3Laplace.pdf",
        "expected_page": 4,
        "retrieved_context": ["Theorem 3.2.1 [chapter 3Laplace.pdf, p. 4]"],
    }
    ok, _ = evaluator.check_citation_format(
        in_scope, "Laplace exists for s > k [chapter 3Laplace.pdf, p. 4]."
    )
    assert ok is True

    no_page, _ = evaluator.check_citation_format(
        in_scope, "Laplace exists for s > k [chapter 3Laplace.pdf]."
    )
    assert no_page is False

    wrong_page, _ = evaluator.check_citation_format(
        in_scope, "Laplace exists for s > k [chapter 3Laplace.pdf, p. 99]."
    )
    assert wrong_page is False

    out_scope = {
        "id": "T2",
        "category": "out_of_scope",
        "expected_source": None,
        "expected_page": None,
        "retrieved_context": ["Chapter 3 Laplace Transform [chapter 3Laplace.pdf, p. 1]"],
    }
    ok_decline, _ = evaluator.check_citation_format(
        out_scope,
        "DFT is not in your notes. Check your Signals & Systems handouts instead.",
    )
    assert ok_decline is True

    bare_decline, _ = evaluator.check_citation_format(out_scope, "Not in your notes.")
    assert bare_decline is False

    hallucinated, _ = evaluator.check_citation_format(
        out_scope, "DFT is computed by summing samples over k."
    )
    assert hallucinated is False


def test_faithfulness_judge_catches_contradiction_and_hallucination() -> None:
    item = {
        "id": "NEG1",
        "category": "everyday",
        "question": "What does Norton's theorem state?",
        "expected_source": "3. EPCE2101 Chapter-1c Handout.pdf",
        "expected_page": 17,
        "required_keywords": ["Norton", "parallel"],
        "retrieved_context": [
            "Norton's theorem states that a linear two-terminal circuit can be replaced by a current source IN in parallel with a resistor RN, where RN is the input resistance when independent sources are turned off. [3. EPCE2101 Chapter-1c Handout.pdf, p. 17]"
        ],
    }
    bad_responses = {
        "NEG1": {
            "id": "NEG1",
            "answer": "In Norton's theorem, independent sources remain active and RN is fixed at 99 ohms [3. EPCE2101 Chapter-1c Handout.pdf, p. 17].",
            "latency_ms": 500,
        }
    }
    report = evaluator.run_evaluation(
        dataset=[item],
        responses_by_id=bad_responses,
        judge=evaluator.build_judge_llm(provider="offline"),
        report_path=None,
    )
    case = report["cases"][0]
    assert case["faithfulness_score"] < evaluator.FAITHFULNESS_THRESHOLD
    assert case["faithfulness_passed"] is False


def test_subgroup_slicing_exposes_regression_in_hard_slice(tmp_path: Path) -> None:
    dataset = evaluator.load_dataset()
    responses = evaluator.load_responses()
    # Break citation format on 3 'hard' questions to simulate a subgroup regression
    for qid in ("Q11", "Q12", "Q13"):
        responses[qid]["answer"] = "Answer without any page citation."

    report = evaluator.run_evaluation(
        dataset=dataset,
        responses_by_id=responses,
        judge=evaluator.build_judge_llm(provider="offline"),
        report_path=tmp_path / "sliced_report.json",
    )
    assert report["slices"]["everyday"]["citation_pass_rate"] == 1.0
    assert report["slices"]["out_of_scope"]["citation_pass_rate"] == 1.0
    assert report["slices"]["hard"]["citation_pass_rate"] == pytest.approx(0.7)
    assert report["overall"]["citation_pass_rate"] == pytest.approx(0.9)


def test_full_30_question_study_companion_evaluation_suite() -> None:
    report_path = EVAL_DIR / "report.json"
    report = evaluator.run_evaluation(report_path=report_path)

    print("\n" + evaluator.format_report_table(report))

    assert report_path.is_file()
    loaded_report = json.loads(report_path.read_text(encoding="utf-8"))
    overall = loaded_report["overall"]
    slices = loaded_report["slices"]

    assert overall["count"] == 30
    assert overall["faithfulness_mean"] > evaluator.FAITHFULNESS_THRESHOLD
    assert overall["citation_pass_rate"] > evaluator.CITATION_PASS_RATE_THRESHOLD
    assert overall["retrieval_relevance_mean"] >= evaluator.RETRIEVAL_RELEVANCE_THRESHOLD
    assert overall["latency_p95_ms"] <= evaluator.MAX_LATENCY_MS

    for slice_name in ("everyday", "hard", "out_of_scope"):
        s = slices[slice_name]
        assert s["count"] == 10
        assert s["faithfulness_mean"] > evaluator.FAITHFULNESS_THRESHOLD
        assert s["citation_pass_rate"] > evaluator.CITATION_PASS_RATE_THRESHOLD
        assert s["retrieval_relevance_mean"] >= evaluator.RETRIEVAL_RELEVANCE_THRESHOLD
        assert s["latency_p95_ms"] <= evaluator.MAX_LATENCY_MS
