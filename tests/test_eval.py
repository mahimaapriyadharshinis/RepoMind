"""Unit tests for eval.run_eval."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from app.retrieve import SearchResult
from eval.run_eval import (
    evaluate_mode,
    format_markdown_table,
    load_questions,
    recall_at_k,
    reciprocal_rank,
    validate_relevant_ids,
)


class FakeRetriever:
    """Returns canned rankings per query for deterministic metric tests."""

    def __init__(self, responses: dict[str, list[str]]) -> None:
        self._responses = responses

    def retrieve(self, query: str, mode: str = "hybrid", top_k: int = 8) -> list[SearchResult]:
        ids = self._responses.get(query, [])[:top_k]
        return [
            SearchResult(chunk={"id": cid}, score=1.0 / rank, rank=rank, mode=mode)
            for rank, cid in enumerate(ids, start=1)
        ]


def test_recall_at_k_partial_full_and_miss() -> None:
    retrieved = ["x", "a", "y", "z", "w", "b"]
    relevant = ["a", "b"]

    assert recall_at_k(retrieved, relevant, k=5) == pytest.approx(0.5)
    assert recall_at_k(retrieved, relevant, k=8) == pytest.approx(1.0)
    assert recall_at_k(["x", "y"], relevant, k=5) == 0.0
    assert recall_at_k(retrieved, [], k=5) == 0.0


def test_reciprocal_rank_positions() -> None:
    assert reciprocal_rank(["a", "b"], ["a"]) == pytest.approx(1.0)
    assert reciprocal_rank(["x", "a", "b"], ["a", "b"]) == pytest.approx(0.5)
    assert reciprocal_rank(["x", "y", "z", "b"], ["a", "b"]) == pytest.approx(0.25)
    assert reciprocal_rank(["x", "y"], ["a"]) == 0.0


def test_evaluate_mode_skips_unanswerable_questions() -> None:
    questions: list[dict[str, Any]] = [
        {"id": 1, "question": "q1", "relevant": ["a", "b"], "type": "multi_function"},
        {"id": 2, "question": "q2", "relevant": ["c"], "type": "single_function"},
        {"id": 3, "question": "q3", "relevant": [], "type": "unanswerable"},
    ]
    retriever = FakeRetriever(
        {
            "q1": ["x", "a", "y", "z", "w", "b"],  # r@5=0.5, r@8=1.0, rr=0.5
            "q2": ["c", "x"],  # r@5=1.0, r@8=1.0, rr=1.0
            "q3": ["x"],  # unanswerable -> excluded from Recall/MRR
        }
    )

    metrics = evaluate_mode(retriever, questions, mode="hybrid", split="all")
    assert metrics.answerable_count == 2
    assert metrics.unanswerable_count == 1
    assert metrics.recall_at_5 == pytest.approx(0.75)
    assert metrics.recall_at_8 == pytest.approx(1.0)
    assert metrics.mrr == pytest.approx(0.75)

    table = format_markdown_table([metrics])
    assert "| hybrid | all | 2 | 1 |" in table
    assert metrics.by_type is not None
    assert metrics.by_type["multi_function"]["recall_at_5"] == pytest.approx(0.5)
    assert metrics.by_type["single_function"]["recall_at_5"] == pytest.approx(1.0)


def test_evaluate_refusals_counts_hits_and_false_refusals() -> None:
    from app.answer import REFUSAL_TOKEN
    from eval.run_eval import evaluate_refusals

    questions: list[dict[str, Any]] = [
        {"id": 1, "question": "ans", "relevant": ["a"], "type": "single_function"},
        {"id": 2, "question": "unans", "relevant": [], "type": "unanswerable"},
    ]
    class RichFakeRetriever:
        def retrieve(self, query: str, mode: str = "hybrid", top_k: int = 8) -> list[SearchResult]:
            return [
                SearchResult(
                    chunk={
                        "id": "a",
                        "file_path": "a.py",
                        "qualname": "a",
                        "kind": "function",
                        "start_line": 1,
                        "end_line": 2,
                        "code": "def a(): pass",
                    },
                    score=0.9,
                    rank=1,
                    mode=mode,
                )
            ]

    metrics = evaluate_refusals(
        RichFakeRetriever(),
        questions,
        mode="hybrid",
        llm_fn=lambda _s, u: REFUSAL_TOKEN if "unans" in u else "Answer [a.py:1-2]",
    )
    assert metrics.unanswerable_total == 1
    assert metrics.unanswerable_refused == 1
    assert metrics.answerable_total == 1
    assert metrics.answerable_false_refusals == 0
    assert metrics.overall_accuracy == pytest.approx(1.0)
    assert metrics.checked_citations_total == 1
    assert metrics.flagged_citations_total == 0
    assert metrics.answers_with_flagged_citations == 0
    assert metrics.answers_missing_citations == 0
    assert metrics.no_valid_citations_refusals == 0
    assert metrics.per_question is not None
    assert len(metrics.per_question) == 2
    assert metrics.per_question[0]["gold_in_top_k"] == 1
    assert metrics.per_question[0]["valid_citations"] == ["a.py:1-2"]
    assert "Answer [a.py:1-2]" in metrics.per_question[0]["answer"]
    assert metrics.per_question[1]["refused"] is True


def test_compare_modes_reports_better_worse_same() -> None:
    from eval.run_eval import compare_modes

    class DualRetriever:
        def retrieve(self, query: str, mode: str, top_k: int = 8) -> list[SearchResult]:
            rankings = {
                ("q1", "a"): ["x"],
                ("q1", "b"): ["t1"],   # b better
                ("q2", "a"): ["t2"],
                ("q2", "b"): ["x"],    # b worse
                ("q3", "a"): ["t3"],
                ("q3", "b"): ["t3"],   # same
            }
            return [
                SearchResult(chunk={"id": cid}, score=1.0, rank=1, mode=mode)
                for cid in rankings.get((query, mode), [])
            ]

    questions = [
        {"id": 1, "question": "q1", "relevant": ["t1"]},
        {"id": 2, "question": "q2", "relevant": ["t2"]},
        {"id": 3, "question": "q3", "relevant": ["t3"]},
        {"id": 4, "question": "q4", "relevant": []},  # unanswerable skipped
    ]
    diff = compare_modes(DualRetriever(), questions, mode_a="a", mode_b="b", k=5)
    assert diff["better_ids"] == [1]
    assert diff["worse_ids"] == [2]
    assert diff["same_ids"] == [3]
    assert diff["sign_test_p"] == pytest.approx(1.0)


def test_exact_sign_test_p_value() -> None:
    from eval.run_eval import exact_sign_test_p_value

    assert exact_sign_test_p_value(0, 0) == pytest.approx(1.0)
    assert exact_sign_test_p_value(5, 0) == pytest.approx(2 / 32)
    assert exact_sign_test_p_value(10, 0) < 0.01


def test_evaluate_mode_exclude_classes_filters_class_chunks() -> None:
    class ClassyRetriever:
        def retrieve(
            self,
            query: str,
            mode: str = "hybrid",
            top_k: int = 8,
            per_source_k: int = 20,
        ) -> list[SearchResult]:
            return [
                SearchResult(chunk={"id": "c1", "kind": "class"}, score=1.0, rank=1, mode=mode),
                SearchResult(chunk={"id": "fn1", "kind": "function"}, score=0.9, rank=2, mode=mode),
            ][:top_k]

    questions = [{"id": 1, "question": "q", "relevant": ["fn1"], "type": "single_function"}]
    with_cls = evaluate_mode(ClassyRetriever(), questions, mode="bm25", exclude_classes=False)
    no_cls = evaluate_mode(ClassyRetriever(), questions, mode="bm25", exclude_classes=True)

    assert with_cls.mrr == pytest.approx(0.5)
    assert no_cls.mrr == pytest.approx(1.0)


def test_load_questions_filters_by_split(tmp_path: Path) -> None:
    data = [
        {"id": 1, "question": "t", "relevant": ["a"], "split": "tune"},
        {"id": 2, "question": "h", "relevant": ["b"], "split": "held_out"},
    ]
    path = tmp_path / "questions.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    assert len(load_questions(path, split="all")) == 2
    assert [q["id"] for q in load_questions(path, split="tune")] == [1]
    assert [q["id"] for q in load_questions(path, split="held_out")] == [2]


def test_validate_relevant_ids_catches_typos() -> None:
    questions = [{"id": 7, "question": "bad", "relevant": ["sessions.py::does_not_exist"]}]
    with pytest.raises(ValueError, match="Q7: sessions.py::does_not_exist"):
        validate_relevant_ids(questions, valid_ids={"sessions.py::Session.send"})
