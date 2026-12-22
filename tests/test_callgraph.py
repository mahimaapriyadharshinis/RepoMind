"""Unit tests for app.callgraph and hybrid_calls expansion."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

from app.callgraph import build_callgraph_from_sources
from app.index import write_bm25_index
from app.parse import parse_source
from app.retrieve import Retriever, SearchResult


def test_callgraph_direct_self_mixin_and_skips() -> None:
    src_a = textwrap.dedent(
        '''\
        def helper():
            return 1

        def dup():
            return "a"

        class Mixin:
            def resolve(self):
                return helper()

        class Worker(Mixin):
            def run(self, obj):
                len([1, 2])          # builtin -> skipped unknown
                obj.send()           # non-self attribute -> skipped other attr
                dup()                # same-file match resolves uniquely
                return self.resolve()
        '''
    )
    src_b = textwrap.dedent(
        '''\
        def dup():
            return "b"

        def caller_of_ambiguous():
            return dup()  # Wait: same-file dup() resolves uniquely to b.py::dup

        def call_helper():
            return helper()  # unique top-level function in a.py
        '''
    )
    src_c = textwrap.dedent(
        '''\
        def cross_dup():
            return 1

        def use_ambig():
            return other_dup()
        '''
    )
    src_d = "def other_dup():\n    return 1\n"
    src_e = "def other_dup():\n    return 2\n"

    sources = {"a.py": src_a, "b.py": src_b, "c.py": src_c, "d.py": src_d, "e.py": src_e}
    chunks = []
    for fp, code in sources.items():
        for c in parse_source(code, file_path=fp):
            chunks.append(c.__dict__)

    graph = build_callgraph_from_sources(sources, chunks, commit="testsha")
    calls = graph["calls"]
    called_by = graph["called_by"]

    # Direct same-file + cross-file unique calls
    assert "a.py::dup" in calls["a.py::Worker.run"]
    assert "a.py::helper" in calls["a.py::Mixin.resolve"]
    assert "a.py::helper" in calls["b.py::call_helper"]

    # self.resolve() inherited from same-file Mixin
    assert "a.py::Mixin.resolve" in calls["a.py::Worker.run"]

    # Inverse edge populated
    assert "a.py::Worker.run" in called_by["a.py::Mixin.resolve"]

    # Ambiguous cross-file call is skipped
    assert "c.py::use_ambig" not in calls

    # Non-self attribute and builtin calls are counted as skipped
    assert graph["stats"]["skipped_other_attr"] >= 1
    assert graph["stats"]["skipped_unknown"] >= 1
    assert graph["stats"]["skipped_ambiguous"] >= 1


def test_expand_with_callgraph_keeps_all_hybrid_hits_and_ranks_neighbors(tmp_path: Path) -> None:
    chunks = [
        {
            "id": f"f.py::fn{i}",
            "file_path": "f.py",
            "kind": "function",
            "name": f"fn{i}",
            "qualname": f"fn{i}",
            "start_line": i,
            "end_line": i + 1,
            "docstring": "Special redirect handler." if i == 24 else "Generic helper.",
            "code": f"def fn{i}(): pass",
        }
        for i in range(25)
    ]
    write_bm25_index({"commit": "abc", "chunks": chunks}, tmp_path / "bm25.json")
    graph = {
        "commit": "abc",
        "stats": {},
        "calls": {
            "f.py::fn0": [f"f.py::fn{i}" for i in range(10, 25)],  # 15 neighbors
        },
        "called_by": {},
    }
    (tmp_path / "callgraph.json").write_text(json.dumps(graph), encoding="utf-8")

    # Hybrid returns 10 hits (ranks 1..10) — none of them must be dropped!
    hybrid_hits = [
        SearchResult(chunk=chunks[i], score=1.0 / (i + 1), rank=i + 1, mode="hybrid")
        for i in range(10)
    ]
    with Retriever(data_dir=tmp_path) as retriever:
        expanded = retriever.expand_with_callgraph(
            "redirect handler",
            hybrid_hits,
            seed_k=5,
            max_extra=3,
        )

    assert len(expanded) == 13  # all 10 hybrid hits kept + top 3 relevant neighbors
    assert [r.chunk["id"] for r in expanded[:10]] == [f"f.py::fn{i}" for i in range(10)]
    assert [r.source for r in expanded[:5]] == ["seed"] * 5
    assert [r.source for r in expanded[5:10]] == ["hybrid"] * 5
    assert [r.source for r in expanded[10:]] == ["call_expand"] * 3
    # fn24 matches "redirect handler" so it beats alphabetical fn10..fn12!
    assert expanded[10].chunk["id"] == "f.py::fn24"


def test_hybrid_calls_can_change_top_5_compared_to_hybrid(tmp_path: Path) -> None:
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, PointStruct, VectorParams

    from app.index import COLLECTION_NAME

    chunks = [
        {
            "id": f"f.py::fn{i}",
            "file_path": "f.py",
            "kind": "function",
            "name": f"fn{i}",
            "qualname": f"fn{i}",
            "start_line": i + 1,
            "end_line": i + 2,
            "docstring": "Entry point." if i == 0 else ("Alpha." if i in (1, 2, 3) else "Other."),
            "code": f"def fn{i}(): pass",
        }
        for i in range(10)
    ]
    write_bm25_index({"commit": "abc", "chunks": chunks}, tmp_path / "bm25.json")
    graph = {
        "commit": "abc",
        "stats": {},
        "calls": {"f.py::fn0": ["f.py::fn9"]},
        "called_by": {},
    }
    (tmp_path / "callgraph.json").write_text(json.dumps(graph), encoding="utf-8")

    client = QdrantClient(":memory:")
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=2, distance=Distance.COSINE),
    )
    # Vector favors fn0..fn3 + fn8 (disagrees with BM25 on the 5th slot, realistic case).
    vectors = (
        [[1.0, 0.0]]
        + [[0.95 - i * 0.05, 0.1] for i in range(1, 4)]
        + [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]
        + [[0.75, 0.2]]
        + [[0.0, 1.0]]
    )
    client.upsert(
        collection_name=COLLECTION_NAME,
        points=[PointStruct(id=i, vector=v, payload=c) for i, (c, v) in enumerate(zip(chunks, vectors))],
    )

    with Retriever(data_dir=tmp_path, embedder=lambda _: [1.0, 0.0], qdrant_client=client) as r:
        hybrid_top5 = [x.chunk["id"] for x in r.retrieve("entry alpha", mode="hybrid", top_k=5, per_source_k=5)]
        calls_top5 = [x.chunk["id"] for x in r.retrieve("entry alpha", mode="hybrid_calls", top_k=5, per_source_k=5)]

    assert "f.py::fn9" not in hybrid_top5
    assert "f.py::fn9" in calls_top5
    assert hybrid_top5 != calls_top5


def test_callgraph_links_unique_constructor_to_init() -> None:
    src = textwrap.dedent(
        '''\
        class Widget:
            def __init__(self, name):
                self.name = name

        def make_widget():
            return Widget("x")
        '''
    )
    chunks = [c.__dict__ for c in parse_source(src, file_path="w.py")]
    graph = build_callgraph_from_sources({"w.py": src}, chunks, commit="abc")
    assert graph["calls"]["w.py::make_widget"] == ["w.py::Widget.__init__"]
    assert graph["stats"]["resolved_ctor"] == 1


def test_callgraph_skips_exception_class_constructors() -> None:
    exc_src = "class ConnectTimeout(Exception):\n    pass\n"
    app_src = "def send():\n    raise ConnectTimeout('boom')\n"
    chunks = [
        *[c.__dict__ for c in parse_source(exc_src, file_path="exceptions.py")],
        *[c.__dict__ for c in parse_source(app_src, file_path="adapters.py")],
    ]
    graph = build_callgraph_from_sources(
        {"exceptions.py": exc_src, "adapters.py": app_src},
        chunks,
        commit="abc",
    )
    assert "adapters.py::send" not in graph["calls"]
    assert graph["stats"]["skipped_exception_ctor"] == 1
