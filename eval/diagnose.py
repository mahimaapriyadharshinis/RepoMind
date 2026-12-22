"""Reproducible pool diagnostic and whole-class chunk ablation for RepoMind."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from app.retrieve import Retriever, reciprocal_rank_fusion
from eval.run_eval import (
    exact_sign_test_p_value,
    load_questions,
    recall_at_k,
    reciprocal_rank,
)

FAST_MODES = ("bm25", "vector", "hybrid", "hybrid_calls")


def run_diagnostics(
    retriever: Any,
    questions: list[dict[str, Any]],
    per_source_k: int = 20,
    seed_k: int = 5,
    max_extra: int = 15,
    filter_fetch_k: int = 30,
    filter_per_source_k: int = 40,
) -> dict[str, Any]:
    """Compute pool coverage, class-chunk slot waste, and class-filter before/after ablation."""
    answerable = [q for q in questions if q.get("relevant")]
    total_gold = sum(len(q["relevant"]) for q in answerable)
    total_slots = len(answerable) * 8

    in_h8 = 0
    in_h12 = 0
    in_h15 = 0
    in_h20 = 0
    in_h35 = 0
    added_by_calls = 0
    missed_even_with_calls = 0
    call_added_examples: list[dict[str, Any]] = []
    class_slots = {m: 0 for m in FAST_MODES}

    for q in answerable:
        gold = set(q["relevant"])
        bm25 = retriever.search_bm25(q["question"], top_k=per_source_k)
        vec = retriever.search_vector(q["question"], top_k=per_source_k)
        h20 = reciprocal_rank_fusion([bm25, vec], k=60)[:per_source_k]
        h20_ids = {x.chunk["id"] for x in h20}
        h8_ids = {x.chunk["id"] for x in h20[:8]}
        h12_ids = {x.chunk["id"] for x in h20[:12]}
        h15_ids = {x.chunk["id"] for x in h20[:15]}

        pool_35 = per_source_k + max_extra
        bm35 = retriever.search_bm25(q["question"], top_k=pool_35)
        vec35 = retriever.search_vector(q["question"], top_k=pool_35)
        h35_ids = {x.chunk["id"] for x in reciprocal_rank_fusion([bm35, vec35], k=60)[:pool_35]}

        neighbors = retriever.select_call_neighbors(
            q["question"], h20, seed_k=seed_k, max_extra=max_extra
        )
        neigh_ids = {x.chunk["id"] for x in neighbors}

        for cid in gold:
            if cid in h8_ids:
                in_h8 += 1
            if cid in h12_ids:
                in_h12 += 1
            if cid in h15_ids:
                in_h15 += 1
            if cid in h20_ids:
                in_h20 += 1
            if cid in h35_ids:
                in_h35 += 1
            if cid not in h20_ids and cid in neigh_ids:
                added_by_calls += 1
                call_added_examples.append({"question_id": q["id"], "chunk_id": cid})
            if cid not in h20_ids and cid not in neigh_ids:
                missed_even_with_calls += 1

        hc8 = retriever.retrieve(q["question"], mode="hybrid_calls", top_k=8)
        for mode_name, lst in (
            ("bm25", bm25[:8]),
            ("vector", vec[:8]),
            ("hybrid", h20[:8]),
            ("hybrid_calls", hc8),
        ):
            class_slots[mode_name] += sum(
                1 for item in lst if item.chunk.get("kind") == "class"
            )

    # Before/after whole-class filtering (post-filtering from filter_fetch_k candidates
    # retrieved with per_source_k=filter_per_source_k so 8 non-class chunks remain).
    class_ablation: dict[str, dict[str, Any]] = {}
    n = len(answerable)
    for mode in FAST_MODES:
        r5_before = r8_before = rr_before = 0.0
        r5_after = r8_after = rr_after = 0.0
        wins_r5 = losses_r5 = ties_r5 = 0
        wins_r8 = losses_r8 = ties_r8 = 0

        for q in answerable:
            gold = q["relevant"]
            base_ids = [item.chunk["id"] for item in retriever.retrieve(q["question"], mode=mode, top_k=8)]
            raw = retriever.retrieve(
                q["question"],
                mode=mode,
                top_k=filter_fetch_k,
                per_source_k=filter_per_source_k,
            )
            no_class_ids = [
                item.chunk["id"] for item in raw if item.chunk.get("kind") != "class"
            ][:8]

            b5, a5 = recall_at_k(base_ids, gold, 5), recall_at_k(no_class_ids, gold, 5)
            b8, a8 = recall_at_k(base_ids, gold, 8), recall_at_k(no_class_ids, gold, 8)
            r5_before += b5
            r8_before += b8
            rr_before += reciprocal_rank(base_ids, gold)
            r5_after += a5
            r8_after += a8
            rr_after += reciprocal_rank(no_class_ids, gold)

            if a5 > b5 + 1e-9:
                wins_r5 += 1
            elif a5 < b5 - 1e-9:
                losses_r5 += 1
            else:
                ties_r5 += 1

            if a8 > b8 + 1e-9:
                wins_r8 += 1
            elif a8 < b8 - 1e-9:
                losses_r8 += 1
            else:
                ties_r8 += 1

        class_ablation[mode] = {
            "before": {
                "recall_at_5": r5_before / n if n else 0.0,
                "recall_at_8": r8_before / n if n else 0.0,
                "mrr": rr_before / n if n else 0.0,
            },
            "after_no_class": {
                "recall_at_5": r5_after / n if n else 0.0,
                "recall_at_8": r8_after / n if n else 0.0,
                "mrr": rr_after / n if n else 0.0,
            },
            "recall_at_5_sign_test": {
                "better": wins_r5,
                "worse": losses_r5,
                "same": ties_r5,
                "p_value": exact_sign_test_p_value(wins_r5, losses_r5),
            },
            "recall_at_8_sign_test": {
                "better": wins_r8,
                "worse": losses_r8,
                "same": ties_r8,
                "p_value": exact_sign_test_p_value(wins_r8, losses_r8),
            },
        }

    return {
        "answerable_count": n,
        "total_gold_chunks": total_gold,
        "total_top_8_slots": total_slots,
        "filter_settings": {
            "fetch_k": filter_fetch_k,
            "per_source_k": filter_per_source_k,
        },
        "pool_coverage": {
            "in_hybrid_top_8": in_h8,
            "in_hybrid_top_12": in_h12,
            "in_hybrid_top_15": in_h15,
            "in_hybrid_top_20": in_h20,
            "in_hybrid_top_35": in_h35,
            "newly_added_by_call_expand": added_by_calls,
            "call_added_examples": call_added_examples,
            "missing_from_h20_plus_calls": missed_even_with_calls,
        },
        "class_chunk_top_8_slots": class_slots,
        "class_ablation": class_ablation,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run pool diagnostics and class-chunk ablation.")
    parser.add_argument("--questions", type=Path, default=Path("eval/questions.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--split", choices=["all", "tune", "held_out"], default="held_out")
    parser.add_argument("--out", type=Path, default=Path("results/held_out_diagnostics.json"))
    args = parser.parse_args()

    questions = load_questions(args.questions, split=args.split)
    with Retriever(data_dir=args.data_dir) as retriever:
        report = run_diagnostics(retriever, questions)

    report["split"] = args.split
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    pc = report["pool_coverage"]
    tg = report["total_gold_chunks"]
    print(f"Pool coverage (n={report['answerable_count']} answerable, {tg} gold chunks):")
    for key in ("in_hybrid_top_8", "in_hybrid_top_12", "in_hybrid_top_15", "in_hybrid_top_20", "in_hybrid_top_35", "newly_added_by_call_expand", "missing_from_h20_plus_calls"):
        print(f"  {key:28s}: {pc[key]}/{tg} ({pc[key]/tg:.1%})")
    print(f"\nClass-chunk top-8 slots (out of {report['total_top_8_slots']}):")
    for mode, count in report["class_chunk_top_8_slots"].items():
        print(f"  {mode:14s}: {count}/{report['total_top_8_slots']} ({count/report['total_top_8_slots']:.1%})")
    print("\nClass-filter ablation (before -> after):")
    for mode, row in report["class_ablation"].items():
        b, a, s5, s8 = row["before"], row["after_no_class"], row["recall_at_5_sign_test"], row["recall_at_8_sign_test"]
        print(
            f"  {mode:14s}: R@5 {b['recall_at_5']:.3f}->{a['recall_at_5']:.3f} (p={s5['p_value']:.3f}, +{s5['better']}/-{s5['worse']}) | "
            f"R@8 {b['recall_at_8']:.3f}->{a['recall_at_8']:.3f} (p={s8['p_value']:.3f}, +{s8['better']}/-{s8['worse']}) | "
            f"MRR {b['mrr']:.3f}->{a['mrr']:.3f}"
        )
    print(f"\nSaved diagnostics to {args.out}")


if __name__ == "__main__":
    main()
