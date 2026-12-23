"""Evaluate RepoMind retrieval modes with Recall@5, Recall@8, and MRR."""

from __future__ import annotations

import argparse
import json
import math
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
    by_type: dict[str, dict[str, float]] | None = None


@dataclass(frozen=True)
class RefusalMetrics:
    """Refusal and citation-check summary across answerable and unanswerable questions."""

    mode: str
    split: str
    unanswerable_total: int
    unanswerable_refused: int
    answerable_total: int
    answerable_false_refusals: int
    overall_accuracy: float
    checked_citations_total: int = 0
    flagged_citations_total: int = 0
    answers_with_flagged_citations: int = 0
    answers_missing_citations: int = 0
    no_valid_citations_refusals: int = 0
    per_question: list[dict[str, Any]] | None = None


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
    exclude_classes: bool = False,
    cache: dict[tuple[str, Any], list[str]] | None = None,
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
    type_buckets: dict[str, list[tuple[float, float, float]]] = {}

    for q in answerable:
        start = time.perf_counter()
        if exclude_classes:
            # Fetch extra candidates so filtering out class chunks still fills top_k.
            raw = retriever.retrieve(q["question"], mode=mode, top_k=30, per_source_k=40)
            results = [item for item in raw if item.chunk.get("kind") != "class"][:top_k]
        else:
            results = retriever.retrieve(q["question"], mode=mode, top_k=top_k)
        latency_ms_sum += (time.perf_counter() - start) * 1000.0

        retrieved_ids = [item.chunk["id"] for item in results]
        if cache is not None:
            cache[(mode, q["id"])] = retrieved_ids
        relevant_ids: list[str] = q["relevant"]

        r5 = recall_at_k(retrieved_ids, relevant_ids, k=5)
        r8 = recall_at_k(retrieved_ids, relevant_ids, k=8)
        rr = reciprocal_rank(retrieved_ids, relevant_ids)
        r5_sum += r5
        r8_sum += r8
        rr_sum += rr

        qtype = str(q.get("type", "unknown"))
        type_buckets.setdefault(qtype, []).append((r5, r8, rr))

    by_type = {
        qtype: {
            "count": float(len(vals)),
            "recall_at_5": sum(v[0] for v in vals) / len(vals),
            "recall_at_8": sum(v[1] for v in vals) / len(vals),
            "mrr": sum(v[2] for v in vals) / len(vals),
        }
        for qtype, vals in sorted(type_buckets.items())
    }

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
        by_type=by_type,
    )


def evaluate_refusals(
    retriever: Any,
    questions: list[dict[str, Any]],
    mode: str = "hybrid_calls_rerank",
    split: str = "all",
    min_score: float | None = None,
    llm_fn: Any | None = None,
) -> RefusalMetrics:
    """Measure how accurately answer_question refuses unanswerable questions."""
    from app.answer import answer_question

    unans_total = 0
    unans_refused = 0
    ans_total = 0
    ans_false_refusal = 0
    checked_total = 0
    flagged_total = 0
    answers_with_flagged = 0
    answers_missing = 0
    no_valid_refusals = 0
    per_question: list[dict[str, Any]] = []

    for q in questions:
        result = answer_question(
            q["question"],
            retriever=retriever,
            mode=mode,  # type: ignore[arg-type]
            min_score=min_score,
            llm_fn=llm_fn,
        )
        gold_ids: list[str] = q.get("relevant", [])
        retrieved_ids = {item.chunk["id"] for item in result.retrieved}
        missing_gold = [cid for cid in gold_ids if cid not in retrieved_ids]
        if result.refused and result.refusal_reason == "no_valid_citations":
            no_valid_refusals += 1
        is_unanswerable = not gold_ids
        if is_unanswerable:
            unans_total += 1
            if result.refused:
                unans_refused += 1
        else:
            ans_total += 1
            if result.refused:
                ans_false_refusal += 1
                flagged_total += len(result.invalid_citations)
                if result.invalid_citations:
                    answers_with_flagged += 1
            else:
                checked_total += len(result.valid_citations)
                flagged_total += len(result.invalid_citations)
                if result.invalid_citations:
                    answers_with_flagged += 1
                elif not result.valid_citations:
                    answers_missing += 1

        per_question.append(
            {
                "id": q["id"],
                "type": q.get("type", "unknown"),
                "question": q["question"],
                "refused": result.refused,
                "refusal_reason": result.refusal_reason,
                "gold_count": len(gold_ids),
                "gold_in_top_k": len(gold_ids) - len(missing_gold),
                "missing_gold": missing_gold,
                "checked_citations": len(result.valid_citations),
                "flagged_citations": len(result.invalid_citations),
                "valid_citations": result.valid_citations,
                "invalid_citations": result.invalid_citations,
                "answer": result.answer,
            }
        )

    total = unans_total + ans_total
    correct = unans_refused + (ans_total - ans_false_refusal)
    return RefusalMetrics(
        mode=mode,
        split=split,
        unanswerable_total=unans_total,
        unanswerable_refused=unans_refused,
        answerable_total=ans_total,
        answerable_false_refusals=ans_false_refusal,
        overall_accuracy=(correct / total) if total else 0.0,
        checked_citations_total=checked_total,
        flagged_citations_total=flagged_total,
        answers_with_flagged_citations=answers_with_flagged,
        answers_missing_citations=answers_missing,
        no_valid_citations_refusals=no_valid_refusals,
        per_question=per_question,
    )


def exact_sign_test_p_value(wins: int, losses: int) -> float:
    """Two-sided exact binomial sign test p-value (p=0.5 under no difference)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def compare_modes(
    retriever: Any,
    questions: list[dict[str, Any]],
    mode_a: str,
    mode_b: str,
    k: int = 5,
    top_k: int = 8,
    cache: dict[tuple[str, Any], list[str]] | None = None,
) -> dict[str, Any]:
    """Compare Recall@k per answerable question: where mode_b is better, worse, or same as mode_a."""
    better: list[Any] = []
    worse: list[Any] = []
    same: list[Any] = []

    for q in questions:
        relevant_ids: list[str] = q.get("relevant", [])
        if not relevant_ids:
            continue
        key_a = (mode_a, q["id"])
        key_b = (mode_b, q["id"])
        if cache is not None and key_a in cache:
            ids_a = cache[key_a]
        else:
            ids_a = [item.chunk["id"] for item in retriever.retrieve(q["question"], mode=mode_a, top_k=top_k)]
        if cache is not None and key_b in cache:
            ids_b = cache[key_b]
        else:
            ids_b = [item.chunk["id"] for item in retriever.retrieve(q["question"], mode=mode_b, top_k=top_k)]
        score_a = recall_at_k(ids_a, relevant_ids, k=k)
        score_b = recall_at_k(ids_b, relevant_ids, k=k)
        if score_b > score_a + 1e-9:
            better.append(q["id"])
        elif score_b < score_a - 1e-9:
            worse.append(q["id"])
        else:
            same.append(q["id"])

    p_value = exact_sign_test_p_value(len(better), len(worse))
    return {
        "mode_a": mode_a,
        "mode_b": mode_b,
        "k": k,
        "better_count": len(better),
        "worse_count": len(worse),
        "same_count": len(same),
        "sign_test_p": p_value,
        "better_ids": better,
        "worse_ids": worse,
        "same_ids": same,
    }


def format_type_breakdown(metrics_list: list[ModeMetrics]) -> str:
    """Format per-question-type metrics as a readable Markdown table."""
    lines = [
        "| Mode | Type | Count | Recall@5 | Recall@8 | MRR |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for m in metrics_list:
        for qtype, vals in (m.by_type or {}).items():
            lines.append(
                f"| {m.mode} | {qtype} | {int(vals['count'])} | "
                f"{vals['recall_at_5']:.3f} | {vals['recall_at_8']:.3f} | {vals['mrr']:.3f} |"
            )
    return "\n".join(lines)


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
    parser.add_argument("--exclude-classes", action="store_true", help="Post-filter kind=='class' chunks (fetches top_k=30, per_source_k=40).")
    parser.add_argument("--check-refusals", action="store_true", help="Also run answer_question refusal accuracy (uses LLM).")
    parser.add_argument("--refusal-mode", default="hybrid_calls_rerank")
    parser.add_argument("--refusal-out", type=Path, default=Path("data/refusal_results.json"))
    parser.add_argument("--compare", nargs=2, metavar=("MODE_A", "MODE_B"), default=None, help="Compare Recall@5 per question (e.g. hybrid_rerank_35 hybrid_calls_rerank).")
    parser.add_argument("--compare-out", type=Path, default=Path("data/compare_results.json"))
    parser.add_argument("--out", type=Path, default=Path("data/eval_results.json"))
    args = parser.parse_args()

    questions = load_questions(args.questions, split=args.split)
    if not questions:
        raise ValueError(f"No questions found in {args.questions} for split={args.split!r}")

    with Retriever(data_dir=args.data_dir) as retriever:
        validate_relevant_ids(questions, set(retriever.chunks_by_id.keys()))
        requested_modes = set(args.modes)
        if args.compare:
            requested_modes.update(args.compare)
        # Warm up dense models once so cold startup doesn't distort first mode's latency.
        if any(mode != "bm25" for mode in requested_modes):
            retriever.search_vector("warmup", top_k=1)
        if any("rerank" in mode for mode in requested_modes):
            retriever._score_pairs("warmup", ["warmup"])
        rankings_cache: dict[tuple[str, Any], list[str]] = {}
        results: list[ModeMetrics] = []
        for mode in args.modes:
            print(f"Evaluating {mode} ({args.split}, exclude_classes={args.exclude_classes})...", flush=True)
            m = evaluate_mode(
                retriever,
                questions,
                mode=mode,
                split=args.split,
                exclude_classes=args.exclude_classes,
                cache=rankings_cache,
            )
            print(
                f"  done: R@5={m.recall_at_5:.3f} R@8={m.recall_at_8:.3f} "
                f"MRR={m.mrr:.3f} avg={m.avg_latency_ms:.1f}ms",
                flush=True,
            )
            results.append(m)
        comparison = (
            compare_modes(
                retriever,
                questions,
                mode_a=args.compare[0],
                mode_b=args.compare[1],
                k=5,
                cache=rankings_cache,
            )
            if args.compare
            else None
        )
        refusal = (
            evaluate_refusals(retriever, questions, mode=args.refusal_mode, split=args.split)
            if args.check_refusals
            else None
        )

    print(format_markdown_table(results))
    if any(m.by_type for m in results):
        print("\n" + format_type_breakdown(results))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps([asdict(m) for m in results], indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved results to {args.out}")

    if comparison is not None:
        args.compare_out.parent.mkdir(parents=True, exist_ok=True)
        args.compare_out.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
        print(
            f"Per-question Recall@5 ({comparison['mode_b']} vs {comparison['mode_a']}): "
            f"better on {comparison['better_count']} {comparison['better_ids']}, "
            f"worse on {comparison['worse_count']} {comparison['worse_ids']}, "
            f"same on {comparison['same_count']} {comparison['same_ids']}, "
            f"sign-test p={comparison['sign_test_p']:.4f} "
            f"(saved to {args.compare_out})"
        )

    if refusal is not None:
        args.refusal_out.parent.mkdir(parents=True, exist_ok=True)
        args.refusal_out.write_text(json.dumps(asdict(refusal), indent=2), encoding="utf-8")
        print(
            f"Refusal accuracy ({refusal.mode}, split={refusal.split}): "
            f"{refusal.overall_accuracy:.3f} "
            f"(unanswerable refused {refusal.unanswerable_refused}/{refusal.unanswerable_total}, "
            f"answerable false refusals {refusal.answerable_false_refusals}/{refusal.answerable_total}; "
            f"checked_cites={refusal.checked_citations_total}, flagged_cites={refusal.flagged_citations_total}, "
            f"answers_flagged={refusal.answers_with_flagged_citations}, answers_missing_cites={refusal.answers_missing_citations}, "
            f"no_valid_citations_fired={refusal.no_valid_citations_refusals}) "
            f"(saved to {args.refusal_out})"
        )


if __name__ == "__main__":
    main()
