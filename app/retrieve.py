"""Search RepoMind chunks with BM25, vector search, or Reciprocal Rank Fusion."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi

from app.index import (
    BGE_QUERY_PREFIX,
    COLLECTION_NAME,
    DEFAULT_EMBEDDING_MODEL,
    format_chunk_text,
    tokenize_code,
)

DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-base"

RetrievalMode = Literal[
    "bm25",
    "vector",
    "hybrid",
    "hybrid_calls",
    "hybrid_rerank",
    "hybrid_rerank_35",
    "hybrid_calls_rerank",
]
VALID_MODES: tuple[RetrievalMode, ...] = (
    "bm25",
    "vector",
    "hybrid",
    "hybrid_calls",
    "hybrid_rerank",
    "hybrid_rerank_35",
    "hybrid_calls_rerank",
)


@dataclass(frozen=True)
class SearchResult:
    """One ranked chunk returned by retrieval."""

    chunk: dict[str, Any]
    score: float
    rank: int
    mode: str
    source: str = ""


def reciprocal_rank_fusion(
    ranked_lists: list[list[SearchResult]],
    k: int = 60,
) -> list[SearchResult]:
    """Merge ranked lists using score = sum(1 / (k + rank)) with 1-indexed ranks."""
    scores: dict[str, float] = {}
    chunks_by_id: dict[str, dict[str, Any]] = {}

    for results in ranked_lists:
        seen_in_list: set[str] = set()
        for rank_idx, item in enumerate(results, start=1):
            chunk_id = item.chunk["id"]
            if chunk_id in seen_in_list:
                continue
            seen_in_list.add(chunk_id)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank_idx)
            chunks_by_id[chunk_id] = item.chunk

    ordered = sorted(
        scores.items(),
        key=lambda pair: (-pair[1], pair[0]),
    )
    return [
        SearchResult(chunk=chunks_by_id[cid], score=score, rank=rank, mode="hybrid")
        for rank, (cid, score) in enumerate(ordered, start=1)
    ]


class Retriever:
    """Loads BM25 and (lazily) Qdrant + embedding model to answer queries."""

    def __init__(
        self,
        data_dir: Path = Path("data"),
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        reranker_model_name: str = DEFAULT_RERANKER_MODEL,
        embedder: Callable[[str], list[float]] | None = None,
        reranker: Callable[[str, list[str]], list[float]] | None = None,
        qdrant_client: QdrantClient | None = None,
    ) -> None:
        self.data_dir = data_dir
        self.model_name = model_name
        self.reranker_model_name = reranker_model_name
        self._embedder = embedder
        self._reranker = reranker
        self._client = qdrant_client
        self._owns_client = qdrant_client is None
        self._model: Any = None
        self._cross_encoder: Any = None
        self._callgraph: dict[str, dict[str, list[str]]] | None = None

        bm25_path = data_dir / "bm25.json"
        if not bm25_path.is_file():
            raise FileNotFoundError(f"BM25 index not found: {bm25_path}")

        bm25_data = json.loads(bm25_path.read_text(encoding="utf-8"))
        self.chunks: list[dict[str, Any]] = bm25_data["chunks"]
        self.chunks_by_id: dict[str, dict[str, Any]] = {
            chunk["id"]: chunk for chunk in self.chunks
        }
        self._bm25 = BM25Okapi(bm25_data["tokenized_docs"])

    def close(self) -> None:
        """Close the local Qdrant connection if we opened it."""
        if self._client is not None and self._owns_client:
            self._client.close()
            self._client = None

    def __enter__(self) -> Retriever:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _get_client(self) -> QdrantClient:
        if self._client is None:
            qdrant_dir = self.data_dir / "qdrant"
            if not qdrant_dir.is_dir():
                raise FileNotFoundError(f"Qdrant index not found: {qdrant_dir}")
            self._client = QdrantClient(path=str(qdrant_dir))
        return self._client

    def _embed_query(self, query: str) -> list[float]:
        if self._embedder is not None:
            return self._embedder(query)

        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)

        text = f"{BGE_QUERY_PREFIX}{query}" if "bge" in self.model_name.lower() else query
        vector = self._model.encode(text, normalize_embeddings=True)
        return vector.tolist()

    def search_bm25(self, query: str, top_k: int = 20) -> list[SearchResult]:
        """Return top_k chunks ranked by BM25 keyword score."""
        tokens = tokenize_code(query)
        if not tokens:
            return []

        raw_scores = self._bm25.get_scores(tokens)
        ranked_indices = sorted(
            range(len(raw_scores)),
            key=lambda i: (-float(raw_scores[i]), self.chunks[i]["id"]),
        )[:top_k]

        return [
            SearchResult(
                chunk=self.chunks[idx],
                score=float(raw_scores[idx]),
                rank=rank,
                mode="bm25",
            )
            for rank, idx in enumerate(ranked_indices, start=1)
        ]

    def search_vector(self, query: str, top_k: int = 20) -> list[SearchResult]:
        """Return top_k chunks ranked by cosine similarity in local Qdrant."""
        query_vec = self._embed_query(query)
        client = self._get_client()
        response = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vec,
            limit=top_k,
        )
        return [
            SearchResult(
                chunk=point.payload or {},
                score=float(point.score),
                rank=rank,
                mode="vector",
            )
            for rank, point in enumerate(response.points, start=1)
        ]

    def _get_callgraph(self) -> dict[str, dict[str, list[str]]]:
        if self._callgraph is None:
            cg_path = self.data_dir / "callgraph.json"
            if not cg_path.is_file():
                raise FileNotFoundError(
                    f"Call graph not found: {cg_path}. Run: python -m app.callgraph"
                )
            self._callgraph = json.loads(cg_path.read_text(encoding="utf-8"))
        return self._callgraph

    def _bm25_scores_by_id(self, query: str) -> dict[str, float]:
        """Return raw BM25 relevance scores keyed by chunk ID for neighbor ranking."""
        tokens = tokenize_code(query)
        if not tokens:
            return {}
        raw_scores = self._bm25.get_scores(tokens)
        return {
            self.chunks[idx]["id"]: float(raw_scores[idx])
            for idx in range(len(self.chunks))
        }

    def select_call_neighbors(
        self,
        query: str,
        hybrid_hits: list[SearchResult],
        seed_k: int = 5,
        max_extra: int = 15,
    ) -> list[SearchResult]:
        """Pick up to max_extra unique 1-hop neighbors of top seeds, ranked by query BM25."""
        graph = self._get_callgraph()
        calls = graph.get("calls", {})
        called_by = graph.get("called_by", {})

        top_seeds = hybrid_hits[:seed_k]
        existing_ids = {item.chunk["id"] for item in hybrid_hits}
        bm25_scores = self._bm25_scores_by_id(query)

        # Track each unique neighbor with its best (lowest) seed rank and BM25 relevance.
        candidates: dict[str, tuple[float, int]] = {}
        for seed_rank, seed in enumerate(top_seeds, start=1):
            seed_id = seed.chunk["id"]
            for neighbor_id in (*calls.get(seed_id, []), *called_by.get(seed_id, [])):
                if neighbor_id in existing_ids or neighbor_id not in self.chunks_by_id:
                    continue
                if neighbor_id not in candidates:
                    candidates[neighbor_id] = (bm25_scores.get(neighbor_id, 0.0), seed_rank)

        ordered = sorted(
            candidates.items(),
            key=lambda item: (-item[1][0], item[1][1], item[0]),
        )[:max_extra]

        return [
            SearchResult(
                chunk=self.chunks_by_id[cid],
                score=rel_score,
                rank=rank,
                mode="hybrid_calls",
                source="call_expand",
            )
            for rank, (cid, (rel_score, _seed_rank)) in enumerate(ordered, start=1)
        ]

    def expand_with_callgraph(
        self,
        query: str,
        hybrid_hits: list[SearchResult],
        seed_k: int = 5,
        max_extra: int = 15,
    ) -> list[SearchResult]:
        """Keep ALL hybrid_hits intact and append up to max_extra query-ranked 1-hop neighbors."""
        base: list[SearchResult] = [
            SearchResult(
                chunk=item.chunk,
                score=item.score,
                rank=rank,
                mode="hybrid_calls",
                source="seed" if rank <= seed_k else "hybrid",
            )
            for rank, item in enumerate(hybrid_hits, start=1)
        ]
        extras = self.select_call_neighbors(
            query=query,
            hybrid_hits=hybrid_hits,
            seed_k=seed_k,
            max_extra=max_extra,
        )
        for offset, item in enumerate(extras, start=1):
            base.append(
                SearchResult(
                    chunk=item.chunk,
                    score=item.score,
                    rank=len(hybrid_hits) + offset,
                    mode="hybrid_calls",
                    source="call_expand",
                )
            )
        return base

    def _score_pairs(self, query: str, texts: list[str]) -> list[float]:
        if self._reranker is not None:
            return self._reranker(query, texts)

        if self._cross_encoder is None:
            from sentence_transformers import CrossEncoder

            # max_length=512 keeps CPU reranking fast; chunk header is already at top.
            self._cross_encoder = CrossEncoder(
                self.reranker_model_name,
                max_length=512,
            )

        pairs = [(query, text) for text in texts]
        scores = self._cross_encoder.predict(pairs)
        return [float(s) for s in scores]

    def rerank(
        self,
        query: str,
        candidates: list[SearchResult],
        mode: str,
        top_k: int = 8,
    ) -> list[SearchResult]:
        """Re-score candidate chunks jointly with the query and keep the best top_k."""
        if not candidates:
            return []

        texts = [format_chunk_text(item.chunk) for item in candidates]
        scores = self._score_pairs(query, texts)
        paired = sorted(
            zip(candidates, scores),
            key=lambda pair: (-pair[1], pair[0].chunk["id"]),
        )[:top_k]

        return [
            SearchResult(
                chunk=item.chunk,
                score=score,
                rank=rank,
                mode=mode,
                source=item.source or "hybrid",
            )
            for rank, (item, score) in enumerate(paired, start=1)
        ]

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "hybrid",
        top_k: int = 20,
        per_source_k: int = 20,
        rrf_k: int = 60,
        seed_k: int = 5,
        max_extra: int = 15,
    ) -> list[SearchResult]:
        """Retrieve chunks using any supported baseline, call-graph, or rerank mode."""
        if mode == "bm25":
            return self.search_bm25(query, top_k=top_k)
        if mode == "vector":
            return self.search_vector(query, top_k=top_k)
        if mode == "hybrid":
            bm25_hits = self.search_bm25(query, top_k=per_source_k)
            vector_hits = self.search_vector(query, top_k=per_source_k)
            return reciprocal_rank_fusion([bm25_hits, vector_hits], k=rrf_k)[:top_k]
        if mode == "hybrid_calls":
            bm25_hits = self.search_bm25(query, top_k=per_source_k)
            vector_hits = self.search_vector(query, top_k=per_source_k)
            hybrid_hits = reciprocal_rank_fusion([bm25_hits, vector_hits], k=rrf_k)[:per_source_k]
            neighbor_hits = self.select_call_neighbors(
                query, hybrid_hits, seed_k=seed_k, max_extra=max_extra
            )
            # Fuse 1-hop neighbors as a third ranked list so relevant neighbors can enter top 5.
            # Note: neighbors are pre-ranked by BM25, so BM25 signal is counted twice here.
            # Compare against hybrid_rerank_35 (no call graph) to isolate call-graph impact cleanly.
            call_only_ids = {item.chunk["id"] for item in neighbor_hits}
            seed_ids = {item.chunk["id"] for item in hybrid_hits[:seed_k]}
            fused = reciprocal_rank_fusion([bm25_hits, vector_hits, neighbor_hits], k=rrf_k)[:top_k]
            return [
                SearchResult(
                    chunk=item.chunk,
                    score=item.score,
                    rank=item.rank,
                    mode="hybrid_calls",
                    source=(
                        "call_expand"
                        if item.chunk["id"] in call_only_ids
                        else ("seed" if item.chunk["id"] in seed_ids else "hybrid")
                    ),
                )
                for item in fused
            ]
        if mode == "hybrid_rerank":
            candidates = self.retrieve(
                query,
                mode="hybrid",
                top_k=per_source_k,
                per_source_k=per_source_k,
                rrf_k=rrf_k,
            )
            return self.rerank(query, candidates, mode="hybrid_rerank", top_k=top_k)
        if mode == "hybrid_rerank_35":
            # Pool-size control: reranks up to per_source_k + max_extra (35) pure hybrid candidates
            # with NO call graph, eliminating candidate-pool-size as a confound vs hybrid_calls_rerank.
            pool_size = per_source_k + max_extra
            candidates = self.retrieve(
                query,
                mode="hybrid",
                top_k=pool_size,
                per_source_k=pool_size,
                rrf_k=rrf_k,
            )
            return self.rerank(query, candidates, mode="hybrid_rerank_35", top_k=top_k)
        if mode == "hybrid_calls_rerank":
            # Fair ablation: keep the exact same top per_source_k (20) hybrid candidates
            # that hybrid_rerank receives, and add up to max_extra (15) call neighbors on top.
            hybrid_hits = self.retrieve(
                query,
                mode="hybrid",
                top_k=per_source_k,
                per_source_k=per_source_k,
                rrf_k=rrf_k,
            )
            candidates = self.expand_with_callgraph(
                query, hybrid_hits, seed_k=seed_k, max_extra=max_extra
            )
            return self.rerank(query, candidates, mode="hybrid_calls_rerank", top_k=top_k)

        raise ValueError(f"Unknown retrieval mode {mode!r}; expected one of {VALID_MODES}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Search indexed RepoMind chunks.")
    parser.add_argument("query", type=str, help="Question or function name")
    parser.add_argument("--mode", choices=VALID_MODES, default="hybrid")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    with Retriever(data_dir=args.data_dir) as retriever:
        results = retriever.retrieve(args.query, mode=args.mode, top_k=args.top_k)

    print(f"Query: {args.query!r} | mode={args.mode} | top_k={args.top_k}")
    for item in results:
        c = item.chunk
        print(
            f"  #{item.rank:2d}  score={item.score:.4f}  "
            f"{c['id']} ({c['file_path']}:{c['start_line']}-{c['end_line']})"
        )


if __name__ == "__main__":
    main()
