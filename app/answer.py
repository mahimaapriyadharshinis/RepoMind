"""Generate grounded, cited answers with citation checking and refusal."""

from __future__ import annotations

import argparse
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import httpx
from dotenv import load_dotenv

from app.retrieve import VALID_MODES, RetrievalMode, Retriever, SearchResult

REFUSAL_TOKEN = "INSUFFICIENT_EVIDENCE"
CITATION_RE = re.compile(r"([A-Za-z0-9_./-]+\.py):(\d+)-(\d+)")

SYSTEM_PROMPT = (
    "You are RepoMind, a strict code question-answering assistant. "
    "Answer ONLY using the provided code chunks. "
    "Cite every claim inline as [file:start-end] using the exact file path and "
    "line numbers shown in the chunk headers. "
    f"If the provided chunks do not contain enough evidence to answer, respond ONLY with: {REFUSAL_TOKEN}"
)

# CrossEncoder (sentence-transformers >=5/6) returns sigmoid probabilities in [0, 1]
# (e.g. ~0.08 on a relevant redirect chunk vs ~0.000 on an unrelated payment query).
# Calibrate this provisional starting value on your 15 tune questions.
DEFAULT_MIN_RERANK_SCORE = 0.005

LlmCallable = Callable[[str, str], str]


@dataclass(frozen=True)
class CitationCheck:
    """Result of checking extracted citations against retrieved chunks."""

    valid_citations: list[str]
    invalid_citations: list[str]

    @property
    def all_valid(self) -> bool:
        return bool(self.valid_citations) and not self.invalid_citations


@dataclass(frozen=True)
class AnswerResult:
    """Structured answer payload returned by answer_question()."""

    question: str
    answer: str
    refused: bool
    refusal_reason: str
    valid_citations: list[str]
    invalid_citations: list[str]
    retrieved: list[SearchResult]
    mode: str
    model: str
    latency_ms: float


def build_prompt(question: str, results: list[SearchResult]) -> str:
    """Format retrieved chunks with exact file:start-end headers for the LLM."""
    blocks: list[str] = []
    for idx, item in enumerate(results, start=1):
        c = item.chunk
        header = f"[{c['file_path']}:{c['start_line']}-{c['end_line']}]"
        blocks.append(
            f"### Chunk {idx}: {header} ({c['qualname']}, kind={c['kind']})\n"
            f"```python\n{c['code']}\n```"
        )
    context = "\n\n".join(blocks)
    return (
        f"Question: {question}\n\n"
        f"Code Chunks:\n{context}\n\n"
        f"Instructions: Answer concisely using ONLY the chunks above. "
        f"Cite each claim as [file:start-end]. "
        f"If the chunks do not answer the question, reply with only {REFUSAL_TOKEN}."
    )


def extract_citations(text: str) -> list[tuple[str, int, int]]:
    """Extract unique (file_path, start_line, end_line) citations in appearance order."""
    found: list[tuple[str, int, int]] = []
    seen: set[tuple[str, int, int]] = set()
    for file_path, start_str, end_str in CITATION_RE.findall(text):
        normalized = file_path.replace("\\", "/").removeprefix("./")
        item = (normalized, int(start_str), int(end_str))
        if item not in seen:
            seen.add(item)
            found.append(item)
    return found


def verify_citations(text: str, results: list[SearchResult]) -> CitationCheck:
    """Check that every citation points inside a retrieved chunk's file and line range."""
    spans: list[tuple[str, int, int]] = [
        (
            str(item.chunk["file_path"]).replace("\\", "/"),
            int(item.chunk["start_line"]),
            int(item.chunk["end_line"]),
        )
        for item in results
    ]

    valid: list[str] = []
    invalid: list[str] = []
    for file_path, start_line, end_line in extract_citations(text):
        label = f"{file_path}:{start_line}-{end_line}"
        matched = (
            start_line <= end_line
            and any(
                span_file == file_path and span_start <= start_line and end_line <= span_end
                for span_file, span_start, span_end in spans
            )
        )
        if matched:
            valid.append(label)
        else:
            invalid.append(label)

    return CitationCheck(valid_citations=valid, invalid_citations=invalid)


def load_llm_config() -> tuple[str, str, str]:
    """Read LLM settings from .env / environment without hardcoding secrets."""
    load_dotenv()
    base_url = os.getenv("LLM_BASE_URL", "").strip().rstrip("/")
    api_key = os.getenv("LLM_API_KEY", "").strip()
    model = os.getenv("LLM_MODEL", "").strip()

    if not base_url or not model:
        raise RuntimeError(
            "Missing LLM_BASE_URL or LLM_MODEL. Copy .env.example to .env and fill it in."
        )
    is_local = "localhost" in base_url or "127.0.0.1" in base_url
    if not api_key and not is_local:
        raise RuntimeError(
            "Missing LLM_API_KEY. Copy .env.example to .env and set your own API key."
        )
    return base_url, api_key, model


def call_llm(
    system_prompt: str,
    user_prompt: str,
    timeout_s: float = 60.0,
    max_retries: int = 3,
    retry_delay_s: float = 2.0,
) -> str:
    """Call any OpenAI-compatible /chat/completions endpoint with retry on 429/5xx."""
    base_url, api_key, model = load_llm_config()
    url = f"{base_url}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    for attempt in range(max_retries + 1):
        try:
            response = httpx.post(url, headers=headers, json=payload, timeout=timeout_s)
        except httpx.TransportError:
            if attempt < max_retries:
                time.sleep(retry_delay_s * (2**attempt))
                continue
            raise
        if response.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
            wait_s = retry_delay_s * (2**attempt)
            time.sleep(wait_s)
            continue
        response.raise_for_status()
        data = response.json()
        return str(data["choices"][0]["message"]["content"]).strip()

    raise RuntimeError("LLM request failed after retries.")


def answer_question(
    question: str,
    retriever: Any,
    mode: RetrievalMode = "hybrid_calls_rerank",
    top_k: int = 8,
    min_score: float | None = None,
    llm_fn: LlmCallable | None = None,
) -> AnswerResult:
    """Retrieve chunks, gate weak evidence, call LLM, and check every citation."""
    start = time.perf_counter()
    results: list[SearchResult] = retriever.retrieve(question, mode=mode, top_k=top_k)

    # Apply raw-logit threshold by default only for reranked modes.
    threshold = min_score
    if threshold is None and "rerank" in mode:
        threshold = DEFAULT_MIN_RERANK_SCORE

    if not results:
        elapsed = (time.perf_counter() - start) * 1000.0
        return AnswerResult(
            question=question,
            answer="I could not find relevant code in the indexed repository to answer this.",
            refused=True,
            refusal_reason="no_results",
            valid_citations=[],
            invalid_citations=[],
            retrieved=[],
            mode=mode,
            model="",
            latency_ms=elapsed,
        )

    if threshold is not None and results[0].score < threshold:
        elapsed = (time.perf_counter() - start) * 1000.0
        return AnswerResult(
            question=question,
            answer="I don't have strong enough evidence in the indexed code to answer this reliably.",
            refused=True,
            refusal_reason="weak_evidence",
            valid_citations=[],
            invalid_citations=[],
            retrieved=results,
            mode=mode,
            model="",
            latency_ms=elapsed,
        )

    prompt = build_prompt(question, results)
    if llm_fn is None:
        # Load .env before reading LLM_MODEL so the very first request reports the real model name.
        load_dotenv()
        active_model = os.getenv("LLM_MODEL", "custom").strip() or "custom"
        caller = call_llm
    else:
        active_model = "injected"
        caller = llm_fn
    raw_answer = caller(SYSTEM_PROMPT, prompt).strip()
    elapsed = (time.perf_counter() - start) * 1000.0

    if REFUSAL_TOKEN in raw_answer:
        return AnswerResult(
            question=question,
            answer="I don't have enough evidence in the retrieved code to answer this question.",
            refused=True,
            refusal_reason="llm_insufficient_evidence",
            valid_citations=[],
            invalid_citations=[],
            retrieved=results,
            mode=mode,
            model=active_model,
            latency_ms=elapsed,
        )

    check = verify_citations(raw_answer, results)
    if not check.valid_citations:
        # Refuse answers with zero citations or only out-of-range/hallucinated citations (e.g. Q26).
        return AnswerResult(
            question=question,
            answer="I cannot verify this answer against the retrieved code, so I am refusing to respond.",
            refused=True,
            refusal_reason="no_valid_citations",
            valid_citations=[],
            invalid_citations=check.invalid_citations,
            retrieved=results,
            mode=mode,
            model=active_model,
            latency_ms=elapsed,
        )

    reason = "invalid_citations" if check.invalid_citations else ""

    return AnswerResult(
        question=question,
        answer=raw_answer,
        refused=False,
        refusal_reason=reason,
        valid_citations=check.valid_citations,
        invalid_citations=check.invalid_citations,
        retrieved=results,
        mode=mode,
        model=active_model,
        latency_ms=elapsed,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask RepoMind a cited code question.")
    parser.add_argument("question", type=str)
    parser.add_argument("--mode", choices=VALID_MODES, default="hybrid_calls_rerank")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--min-score", type=float, default=None)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    with Retriever(data_dir=args.data_dir) as retriever:
        result = answer_question(
            args.question,
            retriever=retriever,
            mode=args.mode,
            top_k=args.top_k,
            min_score=args.min_score,
        )

    print(f"\nAnswer (mode={result.mode}, refused={result.refused}, {result.latency_ms:.0f} ms):")
    print(result.answer)
    if result.refusal_reason:
        print(f"\nStatus/Warning: {result.refusal_reason}")
    print(f"\nChecked citations (in retrieved chunks): {result.valid_citations}")
    print(f"Flagged citations (outside retrieved chunks): {result.invalid_citations}")


if __name__ == "__main__":
    main()
