"""Slow integration tests against the real indexed psf/requests repo in data/."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.retrieve import Retriever

DATA_DIR = Path("data")
HAS_INDEX = (
    (DATA_DIR / "chunks.json").is_file()
    and (DATA_DIR / "bm25.json").is_file()
    and (DATA_DIR / "callgraph.json").is_file()
)

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not HAS_INDEX, reason="Local Requests index not built in data/"),
]


def test_real_chunks_unique_and_line_accurate() -> None:
    payload = json.loads((DATA_DIR / "chunks.json").read_text(encoding="utf-8"))
    chunks = payload["chunks"]
    source_root = Path(payload["repo"]) / payload["source_dir"]

    ids = [chunk["id"] for chunk in chunks]
    assert len(ids) == len(set(ids)), "Duplicate chunk IDs found in data/chunks.json"

    for chunk in chunks:
        src_lines = (source_root / chunk["file_path"]).read_text(encoding="utf-8").splitlines(
            keepends=True
        )
        expected = "".join(src_lines[chunk["start_line"] - 1 : chunk["end_line"]]).rstrip("\n")
        assert chunk["code"] == expected, f"Line mismatch in {chunk['id']}"


def test_real_callgraph_has_redirect_edge_and_no_exception_targets() -> None:
    graph = json.loads((DATA_DIR / "callgraph.json").read_text(encoding="utf-8"))
    assert "sessions.py::SessionRedirectMixin.resolve_redirects" in graph["calls"].get(
        "sessions.py::Session.send", []
    )
    for caller, callees in graph["calls"].items():
        for callee in callees:
            assert not callee.startswith("exceptions.py::"), (
                f"Unexpected exception edge: {caller} -> {callee}"
            )


def test_real_bm25_returns_expected_functions() -> None:
    with Retriever(data_dir=DATA_DIR) as retriever:
        strip_hits = [h.chunk["id"] for h in retriever.retrieve("should_strip_auth", mode="bm25", top_k=5)]
        assert "sessions.py::SessionRedirectMixin.should_strip_auth" in strip_hits

        redirect_hits = [h.chunk["id"] for h in retriever.retrieve("resolve_redirects", mode="bm25", top_k=5)]
        assert "sessions.py::SessionRedirectMixin.resolve_redirects" in redirect_hits
