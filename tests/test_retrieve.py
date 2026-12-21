"""Unit tests for app.index and app.retrieve (offline, no model download)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.index import COLLECTION_NAME, tokenize_code, write_bm25_index
from app.retrieve import Retriever, SearchResult, reciprocal_rank_fusion


def _sample_chunks() -> list[dict[str, Any]]:
    return [
        {
            "id": "sessions.py::SessionRedirectMixin.resolve_redirects",
            "file_path": "sessions.py",
            "kind": "method",
            "name": "resolve_redirects",
            "qualname": "SessionRedirectMixin.resolve_redirects",
            "start_line": 186,
            "end_line": 307,
            "docstring": "Receives a Response and follows HTTP redirects.",
            "code": "def resolve_redirects(self, resp, req):\n    pass",
        },
        {
            "id": "cookies.py::RequestsCookieJar.get",
            "file_path": "cookies.py",
            "kind": "method",
            "name": "get",
            "qualname": "RequestsCookieJar.get",
            "start_line": 211,
            "end_line": 227,
            "docstring": "Dict-like get() for cookies with domain and path.",
            "code": "def get(self, name, default=None):\n    return default",
        },
        {
            "id": "auth.py::HTTPBasicAuth",
            "file_path": "auth.py",
            "kind": "class",
            "name": "HTTPBasicAuth",
            "qualname": "HTTPBasicAuth",
            "start_line": 85,
            "end_line": 113,
            "docstring": "Attaches HTTP Basic Authentication to a Request.",
            "code": "class HTTPBasicAuth:\n    pass",
        },
    ]


def _make_retriever(tmp_path: Path) -> Retriever:
    chunks = _sample_chunks()
    write_bm25_index({"commit": "abc123", "chunks": chunks}, tmp_path / "bm25.json")

    client = QdrantClient(":memory:")
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=3, distance=Distance.COSINE),
    )
    vectors = [
        [1.0, 0.0, 0.0],  # redirects
        [0.0, 1.0, 0.0],  # cookies
        [0.0, 0.0, 1.0],  # auth
    ]
    client.upsert(
        collection_name=COLLECTION_NAME,
        points=[
            PointStruct(id=i, vector=vec, payload=chunk)
            for i, (chunk, vec) in enumerate(zip(chunks, vectors))
        ],
    )

    def fake_embedder(query: str) -> list[float]:
        q = query.lower()
        if "redirect" in q:
            return [1.0, 0.0, 0.0]
        if "cookie" in q:
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]

    return Retriever(data_dir=tmp_path, embedder=fake_embedder, qdrant_client=client)


def test_tokenize_code_splits_snake_and_camel_and_keeps_full() -> None:
    tokens = tokenize_code("HTTPAdapter resolve_redirects")
    assert "httpadapter" in tokens
    assert "http" in tokens
    assert "adapter" in tokens
    assert "resolve_redirects" in tokens
    assert "resolve" in tokens
    assert "redirects" in tokens


def test_reciprocal_rank_fusion_math_and_boost() -> None:
    a = {"id": "a"}
    b = {"id": "b"}
    c = {"id": "c"}

    list1 = [SearchResult(a, 10.0, 1, "bm25"), SearchResult(b, 5.0, 2, "bm25")]
    list2 = [SearchResult(b, 0.9, 1, "vector"), SearchResult(c, 0.8, 2, "vector")]

    fused = reciprocal_rank_fusion([list1, list2], k=60)
    assert [item.chunk["id"] for item in fused] == ["b", "a", "c"]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1].score == pytest.approx(1 / 61)
    assert fused[2].score == pytest.approx(1 / 62)


def test_bm25_finds_exact_function_name(tmp_path: Path) -> None:
    with _make_retriever(tmp_path) as retriever:
        hits = retriever.retrieve("resolve_redirects", mode="bm25", top_k=3)
    assert hits[0].chunk["id"] == "sessions.py::SessionRedirectMixin.resolve_redirects"


def test_vector_and_hybrid_modes(tmp_path: Path) -> None:
    with _make_retriever(tmp_path) as retriever:
        vec_hits = retriever.retrieve("How are cookies read?", mode="vector", top_k=3)
        assert vec_hits[0].chunk["id"] == "cookies.py::RequestsCookieJar.get"

        hyb_hits = retriever.retrieve("HTTPBasicAuth credentials", mode="hybrid", top_k=3)
        assert hyb_hits[0].chunk["id"] == "auth.py::HTTPBasicAuth"
        assert hyb_hits[0].mode == "hybrid"


def test_invalid_mode_raises(tmp_path: Path) -> None:
    with _make_retriever(tmp_path) as retriever:
        with pytest.raises(ValueError, match="Unknown retrieval mode"):
            retriever.retrieve("anything", mode="magic")  # type: ignore[arg-type]
