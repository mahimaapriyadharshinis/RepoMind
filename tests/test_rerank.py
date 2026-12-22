"""Unit tests for BGE reranker modes (offline, with fake reranker)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.index import COLLECTION_NAME, write_bm25_index
from app.retrieve import Retriever


def _make_rerank_retriever(tmp_path: Path) -> Retriever:
    chunks: list[dict[str, Any]] = [
        {
            "id": "sessions.py::Session.send",
            "file_path": "sessions.py",
            "kind": "method",
            "name": "send",
            "qualname": "Session.send",
            "start_line": 1,
            "end_line": 5,
            "docstring": "Send a prepared request.",
            "code": "def send(self, req):\n    return self.resolve_redirects(req)",
        },
        {
            "id": "sessions.py::SessionRedirectMixin.resolve_redirects",
            "file_path": "sessions.py",
            "kind": "method",
            "name": "resolve_redirects",
            "qualname": "SessionRedirectMixin.resolve_redirects",
            "start_line": 10,
            "end_line": 20,
            "docstring": "Follow HTTP redirects.",
            "code": "def resolve_redirects(self, req):\n    pass",
        },
        {
            "id": "utils.py::unrelated",
            "file_path": "utils.py",
            "kind": "function",
            "name": "unrelated",
            "qualname": "unrelated",
            "start_line": 1,
            "end_line": 2,
            "docstring": "Unrelated helper.",
            "code": "def unrelated():\n    return 0",
        },
    ]
    write_bm25_index({"commit": "abc", "chunks": chunks}, tmp_path / "bm25.json")
    graph = {
        "commit": "abc",
        "stats": {},
        "calls": {"sessions.py::Session.send": ["sessions.py::SessionRedirectMixin.resolve_redirects"]},
        "called_by": {},
    }
    (tmp_path / "callgraph.json").write_text(json.dumps(graph), encoding="utf-8")

    client = QdrantClient(":memory:")
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=2, distance=Distance.COSINE),
    )
    vectors = [
        [1.0, 0.0],  # Session.send ranked #1 initially
        [0.0, 1.0],  # resolve_redirects ranked last initially
        [0.9, 0.1],  # unrelated ranked high initially
    ]
    client.upsert(
        collection_name=COLLECTION_NAME,
        points=[
            PointStruct(id=i, vector=v, payload=c)
            for i, (c, v) in enumerate(zip(chunks, vectors))
        ],
    )

    def fake_embedder(_: str) -> list[float]:
        return [1.0, 0.0]

    # Fake reranker loves chunks whose text mentions "Follow HTTP redirects"
    def fake_reranker(_: str, texts: list[str]) -> list[float]:
        return [10.0 if "Follow HTTP redirects" in t else 1.0 for t in texts]

    return Retriever(
        data_dir=tmp_path,
        embedder=fake_embedder,
        reranker=fake_reranker,
        qdrant_client=client,
    )


def test_hybrid_rerank_reorders_candidates(tmp_path: Path) -> None:
    with _make_rerank_retriever(tmp_path) as retriever:
        hits = retriever.retrieve("follow redirects", mode="hybrid_rerank", top_k=2)

    assert len(hits) == 2
    assert hits[0].chunk["id"] == "sessions.py::SessionRedirectMixin.resolve_redirects"
    assert hits[0].mode == "hybrid_rerank"
    assert hits[0].score == 10.0


def test_hybrid_rerank_35_control_uses_expanded_hybrid_pool_without_callgraph(tmp_path: Path) -> None:
    with _make_rerank_retriever(tmp_path) as retriever:
        # Remove callgraph.json to prove hybrid_rerank_35 never depends on the call graph.
        (tmp_path / "callgraph.json").unlink()
        hits = retriever.retrieve(
            "follow redirects",
            mode="hybrid_rerank_35",
            per_source_k=1,
            max_extra=2,
            top_k=3,
        )

    assert hits[0].chunk["id"] == "sessions.py::SessionRedirectMixin.resolve_redirects"
    assert hits[0].mode == "hybrid_rerank_35"
    assert all(h.source != "call_expand" for h in hits)


def test_hybrid_calls_rerank_promotes_call_expand_neighbor(tmp_path: Path) -> None:
    with _make_rerank_retriever(tmp_path) as retriever:
        hits = retriever.retrieve(
            "send request",
            mode="hybrid_calls_rerank",
            per_source_k=1,
            seed_k=1,
            max_extra=5,
            top_k=8,
        )

    assert hits[0].chunk["id"] == "sessions.py::SessionRedirectMixin.resolve_redirects"
    assert hits[0].source == "call_expand"
    assert hits[0].mode == "hybrid_calls_rerank"
    assert len(hits) <= 8


def test_hybrid_calls_rerank_sees_all_hybrid_candidates_plus_neighbors(tmp_path: Path) -> None:
    seen_texts: list[str] = []

    def recording_reranker(_: str, texts: list[str]) -> list[float]:
        seen_texts.extend(texts)
        return [1.0 for _ in texts]

    with _make_rerank_retriever(tmp_path) as retriever:
        retriever._reranker = recording_reranker
        hybrid_ids = {
            item.chunk["id"]
            for item in retriever.retrieve("send request", mode="hybrid", top_k=2, per_source_k=2)
        }
        retriever.retrieve(
            "send request",
            mode="hybrid_calls_rerank",
            per_source_k=2,
            seed_k=1,
            max_extra=5,
            top_k=8,
        )

    joined = "\n".join(seen_texts)
    # Every hybrid candidate MUST also be seen by hybrid_calls_rerank (fair superset ablation).
    for cid in hybrid_ids:
        qualname = cid.split("::", 1)[1]
        assert f"name: {qualname}" in joined
    # Plus the 1-hop call neighbor of seed #1!
    assert "name: SessionRedirectMixin.resolve_redirects" in joined
