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


def test_expand_with_callgraph_respects_seed_k_and_max_extra(tmp_path: Path) -> None:
    chunks = [
        {
            "id": f"f.py::fn{i}",
            "file_path": "f.py",
            "kind": "function",
            "name": f"fn{i}",
            "qualname": f"fn{i}",
            "start_line": i,
            "end_line": i + 1,
            "docstring": "",
            "code": f"def fn{i}(): pass",
        }
        for i in range(25)
    ]
    write_bm25_index({"commit": "abc", "chunks": chunks}, tmp_path / "bm25.json")
    graph = {
        "commit": "abc",
        "stats": {},
        "calls": {
            "f.py::fn0": [f"f.py::fn{i}" for i in range(5, 25)],  # 20 neighbors
        },
        "called_by": {},
    }
    (tmp_path / "callgraph.json").write_text(json.dumps(graph), encoding="utf-8")

    seeds = [
        SearchResult(chunk=chunks[i], score=1.0 / (i + 1), rank=i + 1, mode="hybrid")
        for i in range(10)
    ]
    with Retriever(data_dir=tmp_path) as retriever:
        expanded = retriever.expand_with_callgraph(seeds, seed_k=5, max_extra=15)

    assert len(expanded) == 20  # 5 seeds + 15 extra cap
    assert [r.chunk["id"] for r in expanded[:5]] == [f"f.py::fn{i}" for i in range(5)]
    assert [r.source for r in expanded[:5]] == ["seed"] * 5
    assert [r.source for r in expanded[5:]] == ["call_expand"] * 15
