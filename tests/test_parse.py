"""Unit tests for app.parse."""

from __future__ import annotations

import textwrap
from pathlib import Path

from app.parse import parse_repo, parse_source

SAMPLE_CODE = textwrap.dedent(
    '''\
    def greet(name: str) -> str:
        """Return a greeting."""
        return f"Hello, {name}"


    class Greeter:
        """Handles greetings."""

        @staticmethod
        def loud(name: str) -> str:
            def inner(text: str) -> str:
                return text.upper()

            return inner(name)
    '''
)


def test_parse_source_kinds_ids_and_docstrings() -> None:
    chunks = parse_source(SAMPLE_CODE, file_path="demo.py")
    by_id = {chunk.id: chunk for chunk in chunks}

    assert set(by_id.keys()) == {
        "demo.py::greet",
        "demo.py::Greeter",
        "demo.py::Greeter.loud",
        "demo.py::Greeter.loud.inner",
    }

    assert by_id["demo.py::greet"].kind == "function"
    assert by_id["demo.py::greet"].docstring == "Return a greeting."

    assert by_id["demo.py::Greeter"].kind == "class"
    assert by_id["demo.py::Greeter"].docstring == "Handles greetings."

    assert by_id["demo.py::Greeter.loud"].kind == "method"
    assert by_id["demo.py::Greeter.loud"].docstring == ""

    assert by_id["demo.py::Greeter.loud.inner"].kind == "function"


def test_parse_source_line_numbers_and_decorators() -> None:
    chunks = parse_source(SAMPLE_CODE, file_path="demo.py")
    by_id = {chunk.id: chunk for chunk in chunks}
    lines = SAMPLE_CODE.splitlines()

    # greet spans lines 1..3
    greet = by_id["demo.py::greet"]
    assert (greet.start_line, greet.end_line) == (1, 3)
    assert greet.code == "\n".join(lines[0:3])

    # @staticmethod decorator must be included in loud's span (lines 9..14)
    loud = by_id["demo.py::Greeter.loud"]
    assert (loud.start_line, loud.end_line) == (9, 14)
    assert loud.code.lstrip().startswith("@staticmethod")
    assert loud.code == "\n".join(lines[8:14])


def test_parse_source_empty_file() -> None:
    assert parse_source("", file_path="empty.py") == []


def test_parse_source_skips_typing_overload_stubs() -> None:
    code = textwrap.dedent(
        '''\
        import typing
        from typing import overload

        @overload
        def convert(x: int) -> str: ...

        @typing.overload
        def convert(x: str) -> bytes: ...

        def convert(x: int | str) -> str | bytes:
            """Real implementation."""
            return str(x) if isinstance(x, int) else x.encode()

        class Box:
            @overload
            def get(self, key: int) -> str: ...

            def get(self, key: int) -> str:
                return str(key)
        '''
    )
    chunks = parse_source(code, file_path="ov.py")
    ids = [chunk.id for chunk in chunks]
    assert len(ids) == len(set(ids))
    assert ids == ["ov.py::convert", "ov.py::Box", "ov.py::Box.get"]
    assert chunks[0].docstring == "Real implementation."


def test_parse_repo_records_commit_and_counts(tmp_path: Path) -> None:
    import subprocess

    src = tmp_path / "src" / "pkg"
    src.mkdir(parents=True)
    (src / "mod.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")

    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=t@example.com", "add", "."],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=t@example.com", "commit", "-m", "init"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )

    result = parse_repo(tmp_path, source_subdir="src/pkg")
    assert len(str(result["commit"])) == 40
    assert result["file_count"] == 1
    assert result["chunk_count"] == 1
    assert result["chunks"][0]["id"] == "mod.py::add"  # type: ignore[index]
