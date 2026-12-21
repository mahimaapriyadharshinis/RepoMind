"""Offline unit tests for app.api using FastAPI TestClient."""

from __future__ import annotations

from typing import Any

import httpx
from fastapi.testclient import TestClient

from app.answer import REFUSAL_TOKEN
from app.api import create_app
from app.retrieve import SearchResult


class FakeRetriever:
    def __init__(self, score: float = 0.75) -> None:
        self.chunks: list[dict[str, Any]] = [
            {
                "id": "sessions.py::SessionRedirectMixin.resolve_redirects",
                "file_path": "sessions.py",
                "kind": "method",
                "name": "resolve_redirects",
                "qualname": "SessionRedirectMixin.resolve_redirects",
                "start_line": 186,
                "end_line": 307,
                "docstring": "Follow HTTP redirects.",
                "code": "def resolve_redirects(self, resp, req):\n    yield resp",
            }
        ]
        self._score = score

    def retrieve(self, query: str, mode: str = "hybrid_calls_rerank", top_k: int = 8) -> list[SearchResult]:
        return [
            SearchResult(
                chunk=self.chunks[0],
                score=self._score,
                rank=1,
                mode=mode,
                source="call_expand",
            )
        ]


def test_health_endpoint() -> None:
    app = create_app(retriever=FakeRetriever(), llm_fn=lambda _s, _u: "ok")
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["chunk_count"] == 1
    assert "hybrid_calls_rerank" in body["modes"]


def test_ask_returns_cited_answer_and_chunks() -> None:
    app = create_app(
        retriever=FakeRetriever(score=0.82),
        llm_fn=lambda _s, _u: "Redirects are followed in [sessions.py:186-307].",
    )
    with TestClient(app) as client:
        resp = client.post(
            "/ask",
            json={"question": "Where are redirects followed?", "mode": "hybrid_calls_rerank"},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["refused"] is False
    assert body["valid_citations"] == ["sessions.py:186-307"]
    assert body["invalid_citations"] == []
    assert body["chunks"][0]["source"] == "call_expand"


def test_ask_refuses_when_evidence_weak() -> None:
    app = create_app(
        retriever=FakeRetriever(score=0.0004),
        llm_fn=lambda _s, _u: "should never be called",
    )
    with TestClient(app) as client:
        resp = client.post("/ask", json={"question": "Does Requests brew coffee?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["refused"] is True
    assert body["refusal_reason"] == "weak_evidence"


def test_ask_rejects_invalid_mode() -> None:
    app = create_app(retriever=FakeRetriever(), llm_fn=lambda _s, _u: REFUSAL_TOKEN)
    with TestClient(app) as client:
        resp = client.post("/ask", json={"question": "hi", "mode": "bogus"})
    assert resp.status_code == 422


def test_ask_returns_503_when_llm_config_missing(monkeypatch: Any) -> None:
    monkeypatch.setattr("app.answer.load_dotenv", lambda: False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("LLM_BASE_URL", "https://api.example.com/v1")
    monkeypatch.setenv("LLM_MODEL", "demo-model")
    app = create_app(retriever=FakeRetriever(score=0.8), llm_fn=None)
    with TestClient(app) as client:
        resp = client.post("/ask", json={"question": "Where are redirects followed?"})
    assert resp.status_code == 503
    assert "LLM_API_KEY" in resp.json()["detail"]


def test_ask_rejects_whitespace_only_question() -> None:
    app = create_app(retriever=FakeRetriever(), llm_fn=lambda _s, _u: REFUSAL_TOKEN)
    with TestClient(app) as client:
        resp = client.post("/ask", json={"question": "   "})
    assert resp.status_code == 422


def test_health_reports_degraded_when_vector_index_missing(tmp_path: Any) -> None:
    fake = FakeRetriever()
    fake.data_dir = tmp_path  # empty dir -> no qdrant/ or callgraph.json
    app = create_app(retriever=fake, llm_fn=lambda _s, _u: "ok")
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "degraded"
    assert body["vector_index_ready"] is False
    assert body["callgraph_ready"] is False


def test_ask_rejects_min_score_on_non_reranked_mode() -> None:
    app = create_app(retriever=FakeRetriever(), llm_fn=lambda _s, _u: REFUSAL_TOKEN)
    with TestClient(app) as client:
        resp = client.post("/ask", json={"question": "hi", "mode": "bm25", "min_score": 0.5})
    assert resp.status_code == 422
    assert "reranked" in resp.json()["detail"]


def test_ask_returns_502_on_upstream_http_error() -> None:
    def failing_llm(_: str, __: str) -> str:
        raise httpx.ConnectError("upstream down")

    app = create_app(retriever=FakeRetriever(score=0.8), llm_fn=failing_llm)
    with TestClient(app) as client:
        resp = client.post("/ask", json={"question": "Where are redirects followed?"})
    assert resp.status_code == 502
    assert "ConnectError" in resp.json()["detail"]
