"""Unit tests for app.answer (100% offline with fake retriever and LLM)."""

from __future__ import annotations

import pytest

from app.answer import (
    REFUSAL_TOKEN,
    answer_question,
    build_prompt,
    extract_citations,
    load_llm_config,
    verify_citations,
)
from app.retrieve import SearchResult


class FakeRetriever:
    def __init__(self, results: list[SearchResult]) -> None:
        self._results = results

    def retrieve(self, query: str, mode: str = "hybrid_calls_rerank", top_k: int = 8) -> list[SearchResult]:
        return self._results[:top_k]


def _sample_results(score: float = 0.75) -> list[SearchResult]:
    return [
        SearchResult(
            chunk={
                "id": "sessions.py::SessionRedirectMixin.resolve_redirects",
                "file_path": "sessions.py",
                "kind": "method",
                "name": "resolve_redirects",
                "qualname": "SessionRedirectMixin.resolve_redirects",
                "start_line": 186,
                "end_line": 307,
                "docstring": "Follow HTTP redirects.",
                "code": "def resolve_redirects(self, resp, req):\n    yield resp",
            },
            score=score,
            rank=1,
            mode="hybrid_calls_rerank",
            source="call_expand",
        )
    ]


def test_build_prompt_includes_header_and_code() -> None:
    prompt = build_prompt("Where are redirects followed?", _sample_results())
    assert "[sessions.py:186-307]" in prompt
    assert "def resolve_redirects" in prompt
    assert REFUSAL_TOKEN in prompt


def test_extract_and_verify_citations() -> None:
    results = _sample_results()
    text = (
        "Redirects are followed in [sessions.py:186-307], "
        "specifically around [./sessions.py:210-220]. "
        "Not in [models.py:1-5] or [sessions.py:100-200]."
    )
    extracted = extract_citations(text)
    assert len(extracted) == 4

    check = verify_citations(text, results)
    assert check.valid_citations == ["sessions.py:186-307", "sessions.py:210-220"]
    assert check.invalid_citations == ["models.py:1-5", "sessions.py:100-200"]
    assert not check.all_valid


def test_answer_question_refuses_on_weak_evidence_without_calling_llm() -> None:
    called = False

    def boom_llm(_: str, __: str) -> str:
        nonlocal called
        called = True
        return "should not run"

    retriever = FakeRetriever(_sample_results(score=0.0004))
    result = answer_question(
        "How does Requests charge credit cards?",
        retriever=retriever,
        mode="hybrid_calls_rerank",
        min_score=0.005,
        llm_fn=boom_llm,
    )
    assert result.refused is True
    assert result.refusal_reason == "weak_evidence"
    assert called is False


def test_answer_question_handles_llm_refusal_token() -> None:
    retriever = FakeRetriever(_sample_results(score=0.8))
    result = answer_question(
        "Does Requests train neural networks?",
        retriever=retriever,
        mode="hybrid_calls_rerank",
        llm_fn=lambda _s, _u: REFUSAL_TOKEN,
    )
    assert result.refused is True
    assert result.refusal_reason == "llm_insufficient_evidence"


def test_answer_question_refuses_when_no_valid_citations() -> None:
    retriever = FakeRetriever(_sample_results(score=0.8))
    # Case 1: zero citations at all
    result = answer_question(
        "Where are redirects followed?",
        retriever=retriever,
        mode="hybrid_calls_rerank",
        llm_fn=lambda _s, _u: "Redirects are handled in the session class.",
    )
    assert result.refused is True
    assert result.refusal_reason == "no_valid_citations"
    assert result.valid_citations == []
    assert result.invalid_citations == []

    # Case 2: only invalid/out-of-range citations (mirrors Q26)
    result2 = answer_question(
        "Where are redirects followed?",
        retriever=retriever,
        mode="hybrid_calls_rerank",
        llm_fn=lambda _s, _u: "See [models.py:1-5] and [sessions.py:100-150].",
    )
    assert result2.refused is True
    assert result2.refusal_reason == "no_valid_citations"
    assert result2.valid_citations == []
    assert result2.invalid_citations == ["models.py:1-5", "sessions.py:100-150"]


def test_answer_question_accepts_grounded_cited_answer() -> None:
    retriever = FakeRetriever(_sample_results(score=0.8))
    result = answer_question(
        "Where are redirects followed?",
        retriever=retriever,
        mode="hybrid_calls_rerank",
        llm_fn=lambda _s, _u: "Redirects are followed by resolve_redirects [sessions.py:186-307].",
    )
    assert result.refused is False
    assert result.refusal_reason == ""
    assert result.valid_citations == ["sessions.py:186-307"]
    assert result.invalid_citations == []


def test_answer_question_reports_env_model_on_first_call(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "gemini-2.5-flash")
    monkeypatch.setattr("app.answer.load_dotenv", lambda: True)
    monkeypatch.setattr(
        "app.answer.call_llm",
        lambda _s, _u: "Redirects live in [sessions.py:186-307].",
    )
    retriever = FakeRetriever(_sample_results(score=0.8))
    result = answer_question("Where are redirects followed?", retriever=retriever)
    assert result.model == "gemini-2.5-flash"


def test_load_llm_config_requires_api_key_for_remote_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.answer.load_dotenv", lambda: False)
    monkeypatch.setenv("LLM_BASE_URL", "https://api.example.com/v1")
    monkeypatch.setenv("LLM_MODEL", "demo-model")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="LLM_API_KEY"):
        load_llm_config()


def test_call_llm_retries_on_429(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.answer import call_llm

    class FakeResp:
        def __init__(self, status_code: int, body: dict[str, object]) -> None:
            self.status_code = status_code
            self._body = body

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self) -> dict[str, object]:
            return self._body

    calls = 0

    def fake_post(*args: object, **kwargs: object) -> FakeResp:
        nonlocal calls
        calls += 1
        if calls == 1:
            return FakeResp(429, {})
        return FakeResp(200, {"choices": [{"message": {"content": "ok [a.py:1-2]"}}]})

    monkeypatch.setattr("app.answer.load_llm_config", lambda: ("https://api.example.com/v1", "k", "m"))
    monkeypatch.setattr("app.answer.time.sleep", lambda _: None)
    monkeypatch.setattr("app.answer.httpx.post", fake_post)

    assert call_llm("sys", "user", max_retries=2, retry_delay_s=0.0) == "ok [a.py:1-2]"
    assert calls == 2
