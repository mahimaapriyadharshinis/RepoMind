"""Evaluate RepoMind retrieval modes with Recall@5, Recall@8, and MRR."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from app.retrieve import VALID_MODES, Retriever


@dataclass(frozen=True)
class ModeMetrics:
    """Aggregated retrieval metrics for one mode on a question split."""

    mode: str
    split: str
    answerable_count: int
    unanswerable_count: int
    recall_at_5: float
    recall_at_8: float
    mrr: float
    avg_latency_ms: float


def recall_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float:
    """Fraction of relevant chunk IDs found in the first k retrieved results."""
    if not relevant_ids:
        return 0.0
    relevant_set = set(relevant_ids)
    top_k = set(retrieved_ids[:k])
    return len(top_k & relevant_set) / len(relevant_set)


def reciprocal_rank(retrieved_ids: list[str], relevant_ids: list[str]) -> float:
    """1 / rank of the first relevant chunk (1-indexed), or 0.0 if none found."""
    relevant_set = set(relevant_ids)
    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_set:
            return 1.0 / rank
    return 0.0


def load_questions(questions_path: Path, split: str = "all") -> list[dict[str, Any]]:
    """Load evaluation questions and optionally filter by split (tune/held_out/all)."""
    questions: list[dict[str, Any]] = json.loads(questions_path.read_text(encoding="utf-8"))
    if split == "all":
        return questions
    return [q for q in questions if q.get("split") == split]


def validate_relevant_ids(questions: list[dict[str, Any]], valid_ids: set[str]) -> None:
    """Fail loudly if any question references a chunk ID not present in the index."""
    missing: list[str] = []
    for q in questions:
        for cid in q.get("relevant", []):
            if cid not in valid_ids:
                missing.append(f"Q{q['id']}: {cid}")
    if missing:
        joined = ", ".join(missing)
        raise ValueError(f"Unknown chunk IDs in questions file: {joined}")


def evaluate_mode(
    retriever: Any,
    questions: list[dict[str, Any]],
    mode: str,
    split: str = "all",
    top_k: int = 8,
) -> ModeMetrics:
    """Run one retrieval mode over questions and compute Recall@5, Recall@8, and MRR."""
    answerable = [q for q in questions if q.get("relevant")]
    unanswerable_count = len(questions) - len(answerable)

    if not answerable:
        return ModeMetrics(
            mode=mode,
            split=split,
            answerable_count=0,
            unanswerable_count=unanswerable_count,
            recall_at_5=0.0,
            recall_at_8=0.0,
            mrr=0.0,
            avg_latency_ms=0.0,
        )

    r5_sum = 0.0
    r8_sum = 0.0
    rr_sum = 0.0
    latency_ms_sum = 0.0

    for q in answerable:
        start = time.perf_counter()
        results = retriever.retrieve(q["question"], mode=mode, top_k=top_k)
        latency_ms_sum += (time.perf_counter() - start) * 1000.0

        retrieved_ids = [item.chunk["id"] for item in results]
        relevant_ids: list[str] = q["relevant"]

        r5_sum += recall_at_k(retrieved_ids, relevant_ids, k=5)
        r8_sum += recall_at_k(retrieved_ids, relevant_ids, k=8)
        rr_sum += reciprocal_rank(retrieved_ids, relevant_ids)

    n = len(answerable)
    return ModeMetrics(
        mode=mode,
        split=split,
        answerable_count=n,
        unanswerable_count=unanswerable_count,
        recall_at_5=r5_sum / n,
        recall_at_8=r8_sum / n,
        mrr=rr_sum / n,
        avg_latency_ms=latency_ms_sum / n,
    )


def format_markdown_table(metrics_list: list[ModeMetrics]) -> str:
    """Format ModeMetrics rows as a readable Markdown comparison table."""
    lines = [
        "| Mode | Split | Answerable | Unanswerable | Recall@5 | Recall@8 | MRR | Avg ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in metrics_list:
        lines.append(
            f"| {m.mode} | {m.split} | {m.answerable_count} | {m.unanswerable_count} | "
            f"{m.recall_at_5:.3f} | {m.recall_at_8:.3f} | {m.mrr:.3f} | {m.avg_latency_ms:.1f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RepoMind retrieval modes.")
    parser.add_argument("--questions", type=Path, default=Path("eval/questions.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--modes", nargs="+", default=list(VALID_MODES))
    parser.add_argument("--split", choices=["all", "tune", "held_out"], default="all")
    parser.add_argument("--out", type=Path, default=Path("data/eval_results.json"))
    args = parser.parse_args()

    questions = load_questions(args.questions, split=args.split)
    if not questions:
        raise ValueError(f"No questions found in {args.questions} for split={args.split!r}")

    with Retriever(data_dir=args.data_dir) as retriever:
        validate_relevant_ids(questions, set(retriever.chunks_by_id.keys()))
        # Warm up dense models once so cold startup doesn't distort first mode's latency.
        if any(mode != "bm25" for mode in args.modes):
            retriever.search_vector("warmup", top_k=1)
        if any("rerank" in mode for mode in args.modes):
            retriever._score_pairs("warmup", ["warmup"])
        results = [
            evaluate_mode(retriever, questions, mode=mode, split=args.split)
            for mode in args.modes
        ]

    print(format_markdown_table(results))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps([asdict(m) for m in results], indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()
