"""FastAPI backend exposing RepoMind retrieval and cited Q&A endpoints."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.answer import LlmCallable, answer_question
from app.retrieve import VALID_MODES, RetrievalMode, Retriever


class AskRequest(BaseModel):
    """Input payload for POST /ask."""

    question: str = Field(..., min_length=1, max_length=1000)
    mode: RetrievalMode = "hybrid_calls_rerank"
    top_k: int = Field(default=8, ge=1, le=20)
    min_score: float | None = None


class ChunkResponse(BaseModel):
    """One retrieved chunk returned alongside the answer for inspection."""

    id: str
    file_path: str
    qualname: str
    kind: str
    start_line: int
    end_line: int
    score: float
    rank: int
    source: str
    code: str


class AskResponse(BaseModel):
    """Structured answer payload returned by POST /ask."""

    question: str
    answer: str
    refused: bool
    refusal_reason: str
    valid_citations: list[str]
    invalid_citations: list[str]
    mode: str
    model: str
    latency_ms: float
    chunks: list[ChunkResponse]


class HealthResponse(BaseModel):
    status: str
    chunk_count: int
    vector_index_ready: bool
    callgraph_ready: bool
    modes: list[str]


def create_app(
    retriever: Any | None = None,
    llm_fn: LlmCallable | None = None,
    data_dir: Path | None = None,
) -> FastAPI:
    """Create the FastAPI app (supports injecting fakes for offline tests)."""
    resolved_dir = data_dir or Path(os.getenv("REPOMIND_DATA_DIR", "data"))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owns_retriever = retriever is None
        if owns_retriever:
            app.state.retriever = Retriever(data_dir=resolved_dir)
        else:
            app.state.retriever = retriever
        try:
            yield
        finally:
            if owns_retriever and hasattr(app.state.retriever, "close"):
                app.state.retriever.close()

    app = FastAPI(
        title="RepoMind API",
        description="Call-graph-aware RAG Q&A over a Python repository.",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        active = app.state.retriever
        chunks = getattr(active, "chunks", [])
        data_path = getattr(active, "data_dir", None)

        has_vector = getattr(active, "_client", None) is not None or (
            isinstance(data_path, Path) and (data_path / "qdrant").is_dir()
        )
        has_callgraph = getattr(active, "_callgraph", None) is not None or (
            isinstance(data_path, Path) and (data_path / "callgraph.json").is_file()
        )
        # Injected test fakes without data_dir are treated as ready.
        if data_path is None and not has_vector:
            has_vector = True
        if data_path is None and not has_callgraph:
            has_callgraph = True

        status = "ok" if (chunks and has_vector) else "degraded"
        return HealthResponse(
            status=status,
            chunk_count=len(chunks),
            vector_index_ready=has_vector,
            callgraph_ready=has_callgraph,
            modes=list(VALID_MODES),
        )

    @app.post("/ask", response_model=AskResponse)
    def ask(payload: AskRequest) -> AskResponse:
        clean_question = payload.question.strip()
        if not clean_question:
            raise HTTPException(status_code=422, detail="Question must not be blank.")
        if payload.min_score is not None and "rerank" not in payload.mode:
            raise HTTPException(
                status_code=422,
                detail="min_score only applies to reranked modes (0-1 probability scale).",
            )
        try:
            result = answer_question(
                question=clean_question,
                retriever=app.state.retriever,
                mode=payload.mode,
                top_k=payload.top_k,
                min_score=payload.min_score,
                llm_fn=llm_fn,
            )
        except (RuntimeError, FileNotFoundError) as exc:
            # Clean setup error (e.g. missing .env API key or index files).
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except httpx.HTTPError as exc:
            # Clean upstream LLM failure without leaking secrets or stack traces.
            raise HTTPException(
                status_code=502,
                detail=f"Upstream LLM request failed: {type(exc).__name__}",
            ) from exc

        chunks = [
            ChunkResponse(
                id=str(item.chunk["id"]),
                file_path=str(item.chunk["file_path"]),
                qualname=str(item.chunk["qualname"]),
                kind=str(item.chunk["kind"]),
                start_line=int(item.chunk["start_line"]),
                end_line=int(item.chunk["end_line"]),
                score=float(item.score),
                rank=int(item.rank),
                source=item.source,
                code=str(item.chunk["code"]),
            )
            for item in result.retrieved
        ]
        return AskResponse(
            question=result.question,
            answer=result.answer,
            refused=result.refused,
            refusal_reason=result.refusal_reason,
            valid_citations=result.valid_citations,
            invalid_citations=result.invalid_citations,
            mode=result.mode,
            model=result.model,
            latency_ms=result.latency_ms,
            chunks=chunks,
        )

    return app


app = create_app()
